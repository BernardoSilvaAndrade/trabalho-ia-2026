# Plano do trabalho

Entrega no SIGAA em **03/12/2026**: link do repositório e relatório em PDF.

## Divisão

| Bernardo (10 pontos) | Luiz Fernando (10 pontos) |
|---|---|
| EDA em `notebooks/eda.ipynb` | Revisão de `problem.py` e da formulação |
| `evaluate.py` e `train_models.py`: os cinco modelos | AG em `genetic.py` |
| CLONALG em `immune.py` | PSO em `swarm.py` |
| Texto da Parte 1 e do CLONALG | `experiment.py`: tabelas e curvas de convergência |
| | Texto da Parte 2, montagem do relatório e do README |

Os três otimizadores têm a mesma função, `run(problem, budget, seed)`, e usam só `problem.evaluate(x)`. Assim, cada um trabalha sem esperar o outro.

`run` devolve o melhor vetor, o `Result` dele e o histórico do melhor fitness a cada avaliação.

## Horários de 03/12

| Até | Bernardo | Luiz Fernando |
|---|---|---|
| 21:50 | Criar o repositório público e preencher `data/README.md` | Clonar, instalar e rodar os testes |
| 22:30 | Cinco modelos e gráficos da EDA | AG, PSO e `experiment.py` |
| 22:45 | CLONALG | Teste curto com 1 semente |
| 23:00 | Texto da Parte 1 | Experimento completo e texto da Parte 2 |
| 23:25 | Revisar o relatório (6 a 10 páginas) | Montar o PDF em `reports/relatorio.pdf` |
| 23:40 | Criar a tag `v1.0-submissao` e enviar no SIGAA | Conferir o link e o PDF enviados |

## Conferir antes de enviar

- [ ] O conjunto de teste só foi usado na avaliação final
- [ ] As 10 sementes de cada método e instância estão nas tabelas
- [ ] O relatório responde às perguntas (a) a (d) da seção 3.5 do enunciado
- [ ] Os comandos do README funcionam em um clone novo
- [ ] Os dois sabem explicar todo o código
