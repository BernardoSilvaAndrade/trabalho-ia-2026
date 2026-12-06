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

## Reta final: Bernardo assume o que faltava do Luiz

O Luiz está sem energia. O código dele (AG, PSO e `experiment.py`) já está na main. O que falta fica com o Bernardo, nesta ordem, porque cada passo depende do anterior.

**1. Resultados da Parte 2**
- [x] Corrigir o `--jobs` do `experiment.py`, que quebrava com `python -m`
- [x] Teste curto: `python -m src.optimization.experiment --rapido --jobs 8`
- [x] Rodada completa: `python -m src.optimization.experiment --jobs 8` (80 execuções)
- [x] Conferir em `results/tables/execucoes.csv` as 10 sementes × 4 métodos × 2 instâncias, todas com 200 avaliações

**2. Texto da Parte 2**
- [x] Formulação: variáveis, objetivo, restrição, reparo e instâncias (texto em `reports/texto_parte2.md`)
- [x] AG e PSO: representação, operadores e parâmetros, lidos de `genetic.py` e `swarm.py`
- [x] CLONALG: trocar os números "preliminares" de `reports/texto_bernardo.md` pelos da rodada oficial
- [x] Experimentos: ambiente (`results/ambiente.txt`), sementes, orçamento, tabelas de resumo e estatística, curvas de convergência, boxplots, viabilidade e variabilidade
- [x] Deixar claro que os tempos foram medidos com 8 execuções em paralelo

**3. Relatório em `reports/relatorio.pdf` (6 a 10 páginas)**
- [x] Introdução e identificação do grupo
- [x] Parte 1 (já escrita em `reports/texto_bernardo.md`)
- [x] Parte 2 e experimentos
- [x] Conclusão: o que funcionou, limitações e melhorias
- [x] Referências e instruções de reprodução
- [x] Contar as páginas e conferir se as figuras têm título, eixos e unidades

**4. README**
- [x] Nomes completos dos dois membros
- [x] Como rodar a EDA (`notebooks/eda.ipynb`) e as opções do `experiment.py` (`--rapido`, `--jobs`)
- [x] Onde ficam as tabelas e figuras de cada parte, e os parâmetros dos três algoritmos

**5. Só o Bernardo pode fazer**
- [ ] Confirmar o novo prazo com o professor (adiado para 07/12)
- [ ] Ler `genetic.py` e `swarm.py` até conseguir explicar cada operador
- [ ] Confirmar que o repositório está **público** no GitHub
- [ ] Commit e push: `git add -A && git commit -m "Resultados da Parte 2 e relatório" && git push origin main`
- [ ] Criar e subir a tag: `git tag v1.0-submissao && git push origin v1.0-submissao`
- [ ] Enviar no SIGAA o link do repositório e o PDF
- [ ] Mandar para o Luiz o link e o PDF, para ele conferir quando a energia voltar

## Conferir antes de enviar

- [x] O conjunto de teste só foi usado na avaliação final (Parte 1 conferida; na Parte 2, `f1_no_teste` só roda depois da otimização)
- [x] As 10 sementes de cada método e instância estão nas tabelas
- [x] O relatório responde às perguntas (a) a (d) da seção 3.5 do enunciado (em `reports/texto_bernardo.md`)
- [ ] Os comandos do README funcionam em um clone novo (Parte 1 conferida; falta a Parte 2)
- [ ] Os dois sabem explicar todo o código
