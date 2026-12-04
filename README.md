# Trabalho 2 de Inteligência Artificial

CEFET-MG, Campus Divinópolis. Engenharia de Computação, 2026/2. Prof. Tiago Alves de Oliveira.

**Grupo:** Bernardo e Luiz Fernando

- **Parte 1:** classificação da cultura agrícola recomendada com Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost.
- **Parte 2:** problema 11 da lista oficial, "Otimização de hiperparâmetros de um SVM (C, gamma, kernel) via AG", resolvido com AG, PSO e CLONALG.

## Base de dados

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) (Kaggle): 2200 amostras, 7 atributos numéricos de solo e clima e 22 culturas como alvo. Detalhes em [data/README.md](data/README.md).

## Instalação

Requer Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Se `data/raw/Crop_recommendation.csv` não existir, baixe o arquivo pelo link acima e coloque-o nessa pasta.

## Execução

Rode os comandos na raiz do repositório. As tabelas e figuras são gravadas em `results/`.

```bash
python -m pytest                        # testes do avaliador
python -m src.supervised.train_models   # Parte 1
python -m src.optimization.experiment   # Parte 2
```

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

**Operadores preliminares:**

| Método | Operadores |
|---|---|
| AG | torneio, cruzamento BLX-alfa em C e gamma, kernel herdado de um dos pais, mutação gaussiana e troca de kernel, elitismo |
| PSO | posição e velocidade contínuas com inércia e limites; a terceira coordenada é decodificada em kernel |
| CLONALG | mais clones para os melhores anticorpos, hipermutação menor quanto maior a afinidade, troca dos piores por novos |

**Protocolo:** 200 avaliações da função objetivo por execução e 10 execuções por método e instância, com sementes de 1 a 10. A referência é uma busca aleatória com o mesmo orçamento. A divisão treino/teste e os folds usam a semente 42.

**Testes preliminares:** o kernel polinomial foi excluído porque uma única avaliação chegou a levar 206 s. A instância clima foi incluída porque, com todos os atributos, o F1 satura perto de 0,986. Esses testes usaram só os dados de treino.
