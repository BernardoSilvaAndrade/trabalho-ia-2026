"""Roda AG, PSO, CLONALG e busca aleatoria com o mesmo orcamento e gera tabelas e figuras.

Uso (na raiz do repositorio):
    python -m src.optimization.experiment            # rodada completa (10 sementes, 200 avaliacoes)
    python -m src.optimization.experiment --rapido   # teste curto, grava em results_rapido/
Cada execucao e gravada em results/runs/*.json; rodar de novo reaproveita o que ja existe.
"""
import argparse
import itertools
import json
import os
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.optimization import genetic, immune, swarm
from src.optimization.problem import INSTANCES, LOWER, UPPER, SVMProblem, decode
from src.supervised.preprocess import load_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUDGET = 200
SEMENTES = list(range(1, 11))
ESTILOS = {  # linha e marcador distintos para leitura em preto e branco
    "busca_aleatoria": ("-", "o"), "AG": ("--", "s"), "PSO": ("-.", "^"), "CLONALG": (":", "D"),
}


def busca_aleatoria(problem, budget, seed):
    """Referencia: sorteia candidatos uniformes nos limites. Mesmo contrato dos otimizadores."""
    rng = np.random.default_rng(seed)
    melhor_x, melhor_r, historico = None, None, []
    for _ in range(budget):
        x = rng.uniform(LOWER, UPPER)
        r = problem.evaluate(x)
        if melhor_r is None or r.fitness > melhor_r.fitness:
            melhor_x, melhor_r = x, r
        historico.append(melhor_r.fitness)
    return melhor_x, melhor_r, historico


METODOS = {"busca_aleatoria": busca_aleatoria, "AG": genetic.run, "PSO": swarm.run,
           "CLONALG": immune.run}


@lru_cache(maxsize=1)
def _divisao():
    return load_split()


def f1_no_teste(x, instancia):
    """Avaliacao final: ajusta no treino todo e mede o F1 macro no teste. So usar no fim."""
    X_train, X_test, y_train, y_test = _divisao()
    cols = INSTANCES[instancia]
    modelo = make_pipeline(StandardScaler(), SVC(**decode(x)))
    modelo.fit(X_train[cols], y_train)
    return float(f1_score(y_test, modelo.predict(X_test[cols]), average="macro"))


def executar(instancia, metodo, semente, budget, pasta, refazer=False):
    """Uma execucao independente. Devolve um dicionario (ou None se o metodo nao existe ainda)."""
    arquivo = Path(pasta) / "runs" / f"{instancia}_{metodo}_{semente}.json"
    if arquivo.exists() and not refazer:
        antigo = json.loads(arquivo.read_text())
        if antigo["avaliacoes"] == budget:  # execucao feita com outro orcamento nao serve
            return antigo
    problem = SVMProblem(instancia)
    t0 = time.perf_counter()
    try:
        x, r, historico = METODOS[metodo](problem, budget, semente)
    except NotImplementedError:
        return None
    tempo = time.perf_counter() - t0
    if problem.evaluations != budget or len(historico) != budget:
        raise RuntimeError(f"{metodo} usou {problem.evaluations} avaliacoes, esperado {budget}")
    hp = decode(x)
    reg = {
        "instancia": instancia, "metodo": metodo, "semente": semente,
        "fitness": float(r.fitness), "f1": float(r.f1), "sv_ratio": float(r.sv_ratio),
        "violacao": float(r.violation), "viavel": bool(r.feasible),
        "C": float(hp["C"]), "gamma": float(hp["gamma"]), "kernel": hp["kernel"],
        "avaliacoes": int(problem.evaluations), "tempo_s": tempo,
        "f1_teste": f1_no_teste(x, instancia),
        "x": [float(v) for v in x], "historico": [float(v) for v in historico],
    }
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_text(json.dumps(reg))
    print(f"[ok] {instancia:8s} {metodo:15s} semente {semente:2d}  fitness {reg['fitness']:.4f}  "
          f"{tempo:5.1f}s", flush=True)
    return reg


def resumir(df):
    """Uma linha por metodo com as estatisticas pedidas no enunciado (secao 5)."""
    linhas = []
    for metodo, g in df.groupby("metodo", sort=False):
        q1, q3 = g["fitness"].quantile([0.25, 0.75])
        linhas.append({
            "metodo": metodo, "execucoes": len(g),
            "fitness_melhor": g["fitness"].max(), "fitness_media": g["fitness"].mean(),
            "fitness_desvio": g["fitness"].std(ddof=1) if len(g) > 1 else 0.0,
            "fitness_mediana": g["fitness"].median(), "fitness_iqr": q3 - q1,
            "fitness_pior": g["fitness"].min(),
            "f1_media": g["f1"].mean(), "sv_ratio_media": g["sv_ratio"].mean(),
            "viaveis": f"{int(g['viavel'].sum())}/{len(g)}",
            "avaliacoes": int(g["avaliacoes"].mean()), "tempo_medio_s": g["tempo_s"].mean(),
            "f1_teste_media": g["f1_teste"].mean(),
            "f1_teste_desvio": g["f1_teste"].std(ddof=1) if len(g) > 1 else 0.0,
        })
    return pd.DataFrame(linhas)


def _holm(p):
    """Correcao de Holm para uma lista de p-valores."""
    p = np.asarray(p, dtype=float)
    ordem = np.argsort(p)
    ajustado = np.empty_like(p)
    maximo = 0.0
    for pos, i in enumerate(ordem):
        maximo = max(maximo, (len(p) - pos) * p[i])
        ajustado[i] = min(1.0, maximo)
    return ajustado


def estatistica(df):
    """Mann-Whitney U bilateral entre cada par de metodos (fitness final), com p de Holm."""
    linhas = []
    for a, b in itertools.combinations(list(dict.fromkeys(df["metodo"])), 2):
        xa = df.loc[df["metodo"] == a, "fitness"].to_numpy()
        xb = df.loc[df["metodo"] == b, "fitness"].to_numpy()
        if np.ptp(np.concatenate([xa, xb])) == 0:
            u, p = np.nan, 1.0  # todos iguais: sem diferenca
        else:
            u, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        linhas.append({"metodo_a": a, "metodo_b": b, "mediana_a": np.median(xa),
                       "mediana_b": np.median(xb), "U": u, "p": p})
    out = pd.DataFrame(linhas)
    if len(out):
        out["p_holm"] = _holm(out["p"])
        out["diferenca_a_5pct"] = out["p_holm"] < 0.05
    return out


def para_markdown(df):
    """Tabela em Markdown sem depender do pacote tabulate."""
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    linhas = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    linhas += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(linhas) + "\n"


def _salvar_tabela(df, base):
    df.to_csv(f"{base}.csv", index=False)
    Path(f"{base}.md").write_text(para_markdown(df))


def figura_convergencia(runs, instancia, destino, inicio_zoom=20):
    """Curva media do melhor fitness ate a avaliacao i, com faixa de 1 desvio-padrao.

    Painel da esquerda: execucao inteira. Painel da direita: a partir da avaliacao
    `inicio_zoom`, com o eixo y ampliado, onde as diferencas entre metodos aparecem.
    """
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(12, 4.4))
    medias = []
    for metodo in dict.fromkeys(r["metodo"] for r in runs):
        h = np.array([r["historico"] for r in runs if r["metodo"] == metodo])
        media, desvio = h.mean(axis=0), h.std(axis=0)
        x = np.arange(1, h.shape[1] + 1)
        estilo, marcador = ESTILOS[metodo]
        for eixo in (ax, zoom):
            eixo.plot(x, media, estilo, marker=marcador, markevery=max(1, len(x) // 8), ms=5,
                      label=f"{metodo} (n={len(h)})")
            eixo.fill_between(x, media - desvio, media + desvio, alpha=0.12)
        medias.append(media[inicio_zoom - 1:])
    ax.set_title(f"Convergência na instância {instancia}")
    validos = np.concatenate(medias) if medias and len(medias[0]) else None
    if validos is not None:
        margem = 0.15 * (validos.max() - validos.min() + 1e-4)
        zoom.set_xlim(inicio_zoom, len(x))
        zoom.set_ylim(validos.min() - margem, validos.max() + margem)
    zoom.set_title(f"Detalhe a partir da avaliação {inicio_zoom}")
    for eixo in (ax, zoom):
        eixo.set_xlabel("Avaliações da função objetivo")
        eixo.set_ylabel("Melhor fitness (F1 macro − violação)")
        eixo.grid(alpha=0.3)
    zoom.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(destino, dpi=200)
    plt.close(fig)


def figura_boxplot(df, instancia, destino):
    metodos = list(dict.fromkeys(df["metodo"]))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([df.loc[df["metodo"] == m, "fitness"] for m in metodos], tick_labels=metodos)
    ax.set_title(f"Fitness final por método na instância {instancia}")
    ax.set_xlabel("Método")
    ax.set_ylabel("Fitness final (F1 macro − violação)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(destino, dpi=200)
    plt.close(fig)


def _cpu():
    """Modelo do processador (Linux le de /proc/cpuinfo; outros sistemas, do platform)."""
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("model name"):
                return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def registrar_ambiente(pasta, jobs=1):
    """Grava hardware e versoes (o enunciado pede para relatar o ambiente)."""
    texto = "\n".join([
        f"data: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"sistema: {platform.platform()}",
        f"processador: {_cpu()} ({os.cpu_count()} threads)",
        f"execucoes em paralelo (--jobs): {jobs}",
        f"python: {sys.version.split()[0]}", f"numpy: {np.__version__}",
        f"scipy: {scipy.__version__}", f"scikit-learn: {sklearn.__version__}",
        f"pandas: {pd.__version__}", f"matplotlib: {matplotlib.__version__}",
    ])
    Path(pasta, "ambiente.txt").write_text(texto + "\n")


def agregar(registros, pasta):
    """Gera tabelas e figuras a partir das execucoes (sem rodar nenhum otimizador)."""
    pasta = Path(pasta)
    (pasta / "tables").mkdir(parents=True, exist_ok=True)
    (pasta / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("x", "historico")}
                       for r in registros])
    df.to_csv(pasta / "tables" / "execucoes.csv", index=False)
    for inst in dict.fromkeys(df["instancia"]):
        sub = df[df["instancia"] == inst]
        runs = [r for r in registros if r["instancia"] == inst]
        _salvar_tabela(resumir(sub), pasta / "tables" / f"resumo_{inst}")
        _salvar_tabela(estatistica(sub), pasta / "tables" / f"estatistica_{inst}")
        figura_convergencia(runs, inst, pasta / "figures" / f"convergencia_{inst}.png")
        figura_boxplot(sub, inst, pasta / "figures" / f"boxplot_{inst}.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rapido", action="store_true", help="budget 20, so semente 1, grava em results_rapido/")
    ap.add_argument("--instancias", nargs="+", default=list(INSTANCES), choices=list(INSTANCES))
    ap.add_argument("--metodos", nargs="+", default=list(METODOS), choices=list(METODOS))
    ap.add_argument("--sementes", nargs="+", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1, help="execucoes em paralelo (processos)")
    ap.add_argument("--refazer", action="store_true", help="ignora execucoes ja gravadas")
    a = ap.parse_args(argv)

    budget = a.budget or (20 if a.rapido else BUDGET)
    sementes = a.sementes or ([1] if a.rapido else SEMENTES)
    pasta = Path(__file__).resolve().parents[2] / ("results_rapido" if a.rapido else "results")
    pasta.mkdir(exist_ok=True)
    registrar_ambiente(pasta, a.jobs)

    tarefas = [(i, m, s) for i in a.instancias for m in a.metodos for s in sementes]
    saidas = Parallel(n_jobs=a.jobs)(
        delayed(executar)(i, m, s, budget, pasta, a.refazer) for i, m, s in tarefas)
    ausentes = sorted({m for (_, m, _), r in zip(tarefas, saidas) if r is None})
    for m in ausentes:
        print(f"AVISO: {m} ainda nao implementado; ignorado nesta rodada.")
    registros = [r for r in saidas if r is not None]
    if registros:
        agregar(registros, pasta)
        print(f"Tabelas e figuras em {pasta}")


if __name__ == "__main__":
    # Com "python -m", este arquivo vira o modulo __main__, que os processos do joblib
    # (--jobs > 1) nao conseguem importar. Chamamos main pelo nome real do modulo.
    from src.optimization.experiment import main as _main
    _main()
