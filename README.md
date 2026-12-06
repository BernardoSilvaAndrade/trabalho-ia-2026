# Trabalho 2 de Inteligência Artificial

CEFET-MG, Campus Divinópolis. Engenharia de Computação, 2026/2. Prof. Tiago Alves de Oliveira.

**Grupo:** Bernardo Silva Andrade e Luiz Fernando dos Santos Queiroz

- **Parte 1:** classificação da cultura agrícola recomendada com Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost.
- **Parte 2:** problema 11 da lista oficial, "Otimização de hiperparâmetros de um SVM (C, gamma, kernel) via AG", resolvido com AG, PSO e CLONALG.

O relatório está em [reports/relatorio.pdf](reports/relatorio.pdf).

## Base de dados

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset), de Atharva Ingle, publicado no Kaggle sob a licença Apache 2.0. A base tem 2200 amostras, 7 atributos numéricos de solo e clima e 22 culturas como alvo, com 100 amostras de cada. A licença permite redistribuir o arquivo, por isso ele está em `data/raw/`. Origem, autoria e limitações estão em [data/README.md](data/README.md).

## Instalação

Requer Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Se `data/raw/Crop_recommendation.csv` não existir, baixe o arquivo pelo link acima e coloque-o nessa pasta. Nenhum caminho depende da máquina: todos são relativos à raiz do repositório.

## Execução

Rode os comandos na raiz do repositório, com o ambiente virtual ativado.

### Testes

```bash
python -m pytest
```

Os testes verificam:

- o avaliador e o reparo, com uma solução viável, uma inviável e outra reparada (`test_problem.py`);
- os três otimizadores em um problema controlado com ótimo conhecido: orçamento exato, reprodutibilidade pela semente e limites (`test_genetic.py`, `test_swarm.py` e `test_immune.py`);
- as tabelas e a estatística do experimento (`test_experiment.py`).

A suíte leva cerca de 10 s.

### Parte 1: aprendizado supervisionado

| O quê | Comando | Saídas |
|---|---|---|
| Análise exploratória | abrir `notebooks/eda.ipynb` e executar todas as células | `results/figures/eda_*.png` |
| Cinco modelos | `python -m src.supervised.train_models` (≈ 25 s) | `results/tables/parte1_*.csv`, `results/tables/arvore_regras.txt`, `results/figures/parte1_*.png` |

O notebook usa o kernel do `ipykernel` instalado no ambiente virtual. Ele já está salvo com as saídas, então dá para ler sem executar.

**Protocolo da Parte 1:**

- divisão treino/teste 80/20 estratificada, com semente 42 (`src/supervised/preprocess.py`);
- `GridSearchCV` com `StratifiedKFold(5, shuffle=True, random_state=42)`, só no treino, escolhendo pelo F1 macro;
- escalonamento dentro de um `Pipeline`; no KNN e no SVM, o tipo de escalonamento (nenhum, padronização ou min-max) é um hiperparâmetro da busca;
- o melhor modelo de cada grade é avaliado uma única vez no teste.

Os modelos que usam aleatoriedade (árvore, Random Forest e AdaBoost) têm `random_state=42`. As grades completas estão em `src/supervised/train_models.py`.

| Tabela | Conteúdo |
|---|---|
| `parte1_validacao_cruzada.csv` | melhor configuração de cada modelo, com média e desvio das 4 métricas nos 5 folds |
| `parte1_teste.csv` | as 4 métricas no conjunto de teste (avaliação final) |
| `parte1_grades.csv` | todas as combinações testadas na validação cruzada |
| `parte1_escalonamento.csv` | melhor F1 do KNN e do SVM para cada escalonamento |
| `parte1_importancias.csv` | importância dos atributos na árvore e no Random Forest |

### Parte 2: computação natural

```bash
python -m src.optimization.experiment --rapido --jobs 8   # teste curto: orçamento 20, semente 1, grava em results_rapido/
python -m src.optimization.experiment --jobs 8            # rodada oficial: 4 métodos x 2 instâncias x 10 sementes
```

A rodada oficial levou cerca de 10 min com `--jobs 8` em um Ryzen 5 5600GT (6 núcleos); sem paralelismo, leva cerca de 1 h. Cada execução é gravada em `results/runs/<instância>_<método>_<semente>.json` assim que termina. Rodar o comando de novo reaproveita o que já existe, então uma rodada interrompida continua de onde parou. Para refazer tudo, use `--refazer`. As opções `--instancias`, `--metodos`, `--sementes` e `--budget` restringem a rodada.

| Saída | Conteúdo |
|---|---|
| `results/tables/execucoes.csv` | uma linha por execução: melhor fitness, F1, fração de vetores de suporte, viabilidade, avaliações, tempo e F1 no teste |
| `results/tables/resumo_<instância>.csv/.md` | por método: melhor, média, desvio, mediana, IQR e pior fitness; F1 médio, taxa de viabilidade, avaliações, tempo médio e F1 no teste |
| `results/tables/estatistica_<instância>.csv/.md` | teste de Mann-Whitney bilateral entre cada par de métodos (fitness final), com p-valor corrigido por Holm |
| `results/figures/convergencia_<instância>.png` | melhor fitness em função do número de avaliações (média das 10 sementes ± 1 desvio-padrão) |
| `results/figures/boxplot_<instância>.png` | distribuição do melhor fitness final |
| `results/ambiente.txt` | processador, sistema, versões das bibliotecas e número de execuções em paralelo |

O script `scripts/medir_tempo.py` mede o custo de uma avaliação nos cantos do espaço de busca. Ele foi usado para justificar a exclusão do kernel polinomial.

### Relatório

O relatório é escrito em LaTeX (`reports/relatorio.tex`) e lê as figuras direto de `results/figures/`. Para gerar o PDF de novo depois de rodar as duas partes (requer TeX Live com `latexmk`):

```bash
cd reports && latexmk -pdf relatorio.tex
```

## Sementes

| Onde | Semente |
|---|---|
| Divisão treino/teste e folds (Partes 1 e 2) | 42 |
| Modelos da Parte 1 (árvore, Random Forest, AdaBoost, SVC) | 42 |
| Execuções oficiais da Parte 2 | 1 a 10, as mesmas para todos os métodos |
| Calibração preliminar do CLONALG | 101 a 120, separadas das oficiais |

## Proposta técnica da Parte 2

**Variáveis:** log10(C) em [-2, 3], log10(gamma) em [-4, 1] e kernel em {linear, rbf, sigmoid}. Um candidato é um vetor real de três posições, e a parte inteira da terceira indica o kernel. O kernel linear ignora gamma.

**Função objetivo:** maximizar o F1 macro médio em validação cruzada de 5 folds, só com os dados de treino.

**Restrição:** no máximo 50% das amostras de treino podem ser vetores de suporte, o que limita a complexidade do modelo. Os três métodos maximizam `F1 - violação`. O F1 original e a viabilidade são relatados à parte.

**Reparo:** valores fora dos limites voltam para o limite mais próximo.

**Instâncias:**

| Instância | Atributos |
|---|---|
| completa | N, P, K, temperatura, umidade, pH e chuva |
| clima | temperatura, umidade e chuva |

**Operadores e parâmetros finais:**

| Método | Operadores | Parâmetros |
|---|---|---|
| AG (`genetic.py`) | torneio, cruzamento BLX-alfa em C e gamma, kernel herdado de um dos pais, mutação gaussiana e troca de kernel, elitismo | população 20; elite 2; torneio de 3; cruzamento 0,9 com alfa 0,5; mutação gaussiana por gene com prob. 0,3 e desvio de 10% da amplitude; troca de kernel com prob. 0,15 |
| PSO (`swarm.py`) | posição e velocidade contínuas com inércia, melhor individual e global, limite de velocidade; a terceira coordenada é decodificada em kernel; a velocidade zera na coordenada que bate no limite | 20 partículas; inércia de 0,9 caindo linearmente até 0,4; c1 = c2 = 1,5; velocidade máxima de 20% da amplitude |
| CLONALG (`immune.py`) | seleção dos melhores, clones proporcionais à posição no ranking, hipermutação gaussiana menor quanto maior a afinidade, troca de kernel com novo gamma, substituição dos piores por aleatórios | população 10; 5 selecionados; β = 1 (22 clones por geração); ρ = 2; passo de 0,25 da amplitude; troca de kernel com prob. até 0,5; 2 novos por geração |

**Protocolo:** 200 avaliações da função objetivo por execução e 10 execuções por método e instância, com sementes de 1 a 10. Todas as avaliações contam, incluindo as da população inicial. A referência é uma busca aleatória com o mesmo orçamento. A divisão treino/teste e os folds usam a semente 42. O F1 no teste da melhor solução de cada execução é medido só depois da otimização.

**Testes preliminares:** o kernel polinomial foi excluído porque uma única avaliação chegou a levar 206 s. A instância clima foi incluída porque, com todos os atributos, o F1 satura perto de 0,986. Os parâmetros do CLONALG foram calibrados nas sementes 101 a 120 (ver `reports/texto_bernardo.md`). Esses testes usaram só os dados de treino.

## Estrutura

```
data/            base (raw/) e sua documentação
notebooks/       eda.ipynb
src/supervised/  preprocess.py, evaluate.py, train_models.py (Parte 1)
src/optimization/problem.py (avaliador único), genetic.py, swarm.py, immune.py, experiment.py
scripts/         medir_tempo.py
tests/           testes do avaliador, dos otimizadores e do experimento
results/         tables/, figures/, runs/ e ambiente.txt (gerados pelos comandos acima)
reports/         relatorio.pdf e textos do relatório
```
