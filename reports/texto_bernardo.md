# Texto do Bernardo para o relatório

Seções prontas para entrar no relatório: Parte 1 inteira e o CLONALG da Parte 2. Todos os números vêm de `python -m src.supervised.train_models` (tabelas `results/tables/parte1_*.csv`) e de `notebooks/eda.ipynb`. Se o código for rodado de novo, os valores devem se repetir, porque todas as sementes são fixas (42).

---

## 2. Parte 1: aprendizado supervisionado

### 2.1 Base de dados e justificativa

Usamos o *Crop Recommendation Dataset*, publicado no Kaggle por Atharva Ingle (versão 1, de 19/12/2020, licença Apache 2.0; <https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset>). Cada linha descreve as condições de um local e a cultura recomendada para ele. São 2200 amostras e sete atributos numéricos:

- nitrogênio (N), fósforo (P) e potássio (K) do solo, como razões;
- temperatura (°C);
- umidade relativa (%);
- pH do solo;
- chuva (mm).

O alvo `label` tem 22 culturas, como arroz, milho, café e maçã. A tarefa é de **classificação multiclasse**.

Escolhemos essa base por três motivos: o domínio é concreto (agricultura de precisão), todos os atributos têm significado físico e a tarefa tem classes suficientes para que os cinco classificadores se diferenciem. Segundo o autor, a base foi construída "aumentando" dados públicos indianos de chuva, clima e fertilizantes. Ela não é, portanto, uma coleta direta em campo, e essa é sua principal limitação (seção 2.6).

### 2.2 Análise exploratória

O notebook `notebooks/eda.ipynb` traz as tabelas e os gráficos. Os principais achados são estes:

- **Qualidade:** não há valores ausentes, linhas duplicadas nem vetores de atributos repetidos com rótulos diferentes. Nenhum registro foi removido ou imputado.
- **Alvo:** as 22 classes têm exatamente 100 amostras cada (figura `eda_classes.png`). Não há desbalanceamento, então a acurácia não é enganada por uma classe majoritária e coincide com a revocação macro. Mesmo assim, usamos o F1 macro como métrica principal, porque ele mostra se alguma cultura específica é mal classificada.
- **Escalas:** são muito diferentes entre atributos. A chuva vai de 20 a 300 mm, K de 5 a 205 e o pH de 3,5 a 9,9. K e P têm caudas à direita e a umidade é bimodal (figura `eda_histogramas.png`).
- **Valores extremos:** pelo critério de 1,5 IQR há de 30 a 200 valores extremos por atributo. Todos os 200 extremos de K são de maçã e uva, culturas que exigem muito potássio. Como são característica da classe, e não erro de medida, **os extremos foram mantidos**.
- **Perfil por cultura:** cada cultura tem uma faixa estreita de valores (figuras `eda_perfil_culturas.png` e `eda_boxplots.png`). Por exemplo, o arroz tem a maior chuva, o melão quase não tem chuva, e o grão-de-bico e o feijão-roxo têm umidade abaixo de 25%. Isso indica que a tarefa é fácil para modelos flexíveis. As culturas mais parecidas entre si são as leguminosas (lentilha, feijão-preto e feijão-mungo) e o par juta e arroz.
- **Correlação:** só P e K são fortemente correlacionados (0,74), e essa correlação vem de maçã e uva. Os demais pares ficam abaixo de 0,25 em valor absoluto. Com sete atributos pouco redundantes, **não fizemos seleção de atributos**.

### 2.3 Pré-processamento e protocolo de validação

1. **Divisão treino/teste** antes de qualquer ajuste: 80/20, estratificada pela cultura, com semente 42. Isso dá 1760 amostras de treino e 440 de teste, 20 por classe (`src/supervised/preprocess.py`).
2. **Seleção de hiperparâmetros** com `GridSearchCV` em validação cruzada estratificada de 5 folds sobre o treino, também com semente 42. O critério de escolha é o F1 macro médio nos folds. Os mesmos folds e as mesmas quatro métricas (acurácia, precisão macro, revocação macro e F1 macro) valem para os cinco modelos.
3. **Escalonamento dentro de um `Pipeline`:** em cada fold, o escalonador é ajustado só na parte de treino daquele fold, o que evita vazamento. No KNN e no SVM, o tipo de escalonamento é um hiperparâmetro da busca, com três opções: nenhum, padronização (z-score) ou min-max. Nas árvores e nos ensembles de árvores não há escalonamento, porque divisões por limiar não dependem da escala.
4. **Teste final:** o melhor modelo de cada grade é reajustado em todo o treino e avaliado **uma única vez** no teste. O teste não participou de nenhuma escolha de modelo, atributo ou hiperparâmetro.

Todas as sementes (divisão, folds, árvores, florestas e AdaBoost) são 42.

### 2.4 Modelos e hiperparâmetros investigados

A tabela abaixo mostra as grades de busca (tabela completa em `results/tables/parte1_grades.csv`). Os valores escolhidos pela validação cruzada estão em negrito.

| Modelo | Grade | Combinações |
|---|---|---|
| Árvore de Decisão | critério {**gini**, entropia}; profundidade {3, 5, 8, 12, **sem limite**}; mín. amostras por folha {**1**, 5, 10} | 30 |
| KNN | escalonamento {nenhum, padronização, **min-max**}; k {1, **3**, 5, 7, 11, 15, 21, 31}; pesos {uniforme, **distância**} | 48 |
| SVM | escalonamento {**nenhum**, padronização}; kernel **linear** com C {0,1, 1, **10**, 100}; kernel RBF com C {0,1, 1, 10, 100} e gamma {scale, 0,01, 0,1, 1} | 40 |
| Random Forest | árvores {25, 50, 100, **300**}; profundidade {3, 6, **sem limite**}; atributos por divisão {**√7**, todos} | 24 |
| AdaBoost | profundidade da árvore base {1, **3**}; estimadores {25, 50, 100, **200**}; taxa de aprendizado {0,1, 0,5, **1,0**} | 24 |

A figura `parte1_hiperparametros.png` mostra como o F1 da validação cruzada varia com os principais hiperparâmetros de cada modelo.

**Árvore de Decisão.** A árvore escolhida não tem limite de profundidade e chega a 17 níveis e 38 folhas. Com profundidade 3, ela tem no máximo 8 folhas para 22 classes, e o F1 cai para 0,17. As primeiras regras são fáceis de interpretar (figura `parte1_arvore.png` e arquivo `results/tables/arvore_regras.txt`):

- chuva ≤ 30,2 mm separa sozinha todo o melão (4,5% do treino);
- entre as demais, umidade ≤ 28% isola grão-de-bico e feijão-roxo, que depois se separam por K ≤ 50;
- P > 107,5 isola maçã e uva, que depois se separam por chuva ≤ 87,5 mm.

Pela redução de impureza, os atributos mais usados são chuva (0,35), P (0,22) e umidade (0,15). O pH quase não aparece (0,01), como mostra a figura `parte1_importancias.png`.

**KNN.** Testamos oito valores de k. O F1 é máximo com k = 3 e cai de forma constante para k maiores. Com k = 31 ele fica entre 0,91 e 0,95, conforme o escalonamento, porque a vizinhança passa a incluir culturas vizinhas no espaço de atributos. O efeito do escalonamento é discutido na seção 2.6(c).

**SVM.** Comparamos dois kernels: o linear, mais simples e interpretável, e o RBF, que forma fronteiras não lineares. Variamos também C (regularização) e gamma (alcance do kernel RBF). O kernel linear com C = 10 foi o melhor. O RBF chega a 0,985, praticamente empatado, mas só com escalonamento e gamma adequado.

**Random Forest.** Cada árvore é treinada em uma amostra *bootstrap* do treino (*bagging*) e considera só um subconjunto aleatório de √7 ≈ 2 atributos em cada divisão. As duas fontes de aleatoriedade tornam as árvores diferentes entre si, e a votação da maioria reduz a variância de árvores profundas, que individualmente se ajustam demais ao treino. O F1 sobe de 25 para 100 árvores e estabiliza depois disso: 300 árvores ganham só 0,00001 em relação a 100. Limitar a profundidade a 3 derruba o F1 para menos de 0,92, abaixo da árvore única sem limite.

**AdaBoost.** As árvores base são treinadas **em sequência**. Depois de cada uma, os pesos dos exemplos que ela errou aumentam, então a próxima árvore se concentra nos casos difíceis. Cada árvore recebe na votação um peso maior quanto menor for seu erro ponderado (algoritmo SAMME, para várias classes). A árvore base faz toda a diferença: com tocos (profundidade 1), uma única divisão não separa 22 classes, e o F1 não passa de 0,32 mesmo com 200 estimadores. Com profundidade 3, o F1 chega a 0,989. Com árvores base de profundidade 3, mais estimadores ajudam até 200, e a taxa 0,1 é lenta demais para esse número de rodadas (F1 de 0,93).

### 2.5 Resultados

**Validação cruzada** (5 folds, só no treino; média ± desvio-padrão nos folds; `parte1_validacao_cruzada.csv`):

| Modelo | Acurácia | Precisão macro | Revocação macro | F1 macro |
|---|---|---|---|---|
| Árvore de Decisão | 0,9852 ± 0,0068 | 0,9865 ± 0,0061 | 0,9852 ± 0,0068 | 0,9852 ± 0,0068 |
| KNN | 0,9813 ± 0,0050 | 0,9829 ± 0,0036 | 0,9813 ± 0,0050 | 0,9812 ± 0,0051 |
| SVM | 0,9858 ± 0,0040 | 0,9873 ± 0,0034 | 0,9858 ± 0,0040 | 0,9858 ± 0,0040 |
| Random Forest | **0,9938 ± 0,0055** | **0,9945 ± 0,0047** | **0,9938 ± 0,0055** | **0,9937 ± 0,0056** |
| AdaBoost | 0,9892 ± 0,0045 | 0,9900 ± 0,0043 | 0,9892 ± 0,0045 | 0,9892 ± 0,0045 |

**Teste final** (440 amostras, avaliação única; `parte1_teste.csv`):

| Modelo | Acurácia | Precisão macro | Revocação macro | F1 macro | Erros |
|---|---|---|---|---|---|
| Árvore de Decisão | 0,9795 | 0,9806 | 0,9795 | 0,9794 | 9 |
| KNN | 0,9818 | 0,9823 | 0,9818 | 0,9817 | 8 |
| SVM | 0,9886 | 0,9896 | 0,9886 | 0,9886 | 5 |
| Random Forest | 0,9932 | 0,9935 | 0,9932 | 0,9932 | 3 |
| AdaBoost | **0,9977** | **0,9978** | **0,9977** | **0,9977** | 1 |

As matrizes de confusão de teste dos cinco modelos estão em `results/figures/parte1_confusao_*.png`. Os erros se concentram em dois grupos. O primeiro são as leguminosas: a árvore troca feijão-preto por lentilha, e lentilha por feijão-mungo. O segundo é o par juta e arroz, que aparece em quatro dos cinco modelos. São justamente as culturas de perfil parecido apontadas na EDA. O único erro do AdaBoost é um feijão-preto classificado como milho.

### 2.6 Discussão

**(a) Qual modelo teve o melhor desempenho, e segundo qual métrica?** Pelo critério definido antes do teste, o F1 macro na validação cruzada, o melhor foi o **Random Forest** (0,9937). No teste, o maior F1 macro foi do **AdaBoost** (0,9977, 1 erro), seguido do Random Forest (0,9932, 3 erros). Essa diferença de 2 amostras em 440 está dentro do desvio-padrão da validação cruzada (cerca de 0,005, ou seja, umas 2 amostras em cada fold de 352). Por isso, não dá para dizer que um dos dois é melhor. Como as classes são balanceadas, as quatro métricas ordenam os modelos da mesma forma, e a acurácia é sempre igual à revocação macro.

**(b) Random Forest e AdaBoost superaram a árvore individual?** Sim, nesta base e com estas grades. Na validação cruzada, o Random Forest ficou 0,009 acima da árvore e o AdaBoost 0,004 acima. No teste, os erros caíram de 9 (árvore) para 3 e 1. A melhora veio da redução de variância: a árvore única sem limite de profundidade é instável (desvio de 0,0068 entre folds), e a média de 300 árvores diferentes corrige parte desses erros. Mas o ensemble **não é superior por si só**. Um AdaBoost de tocos (F1 de até 0,32) e um Random Forest de profundidade 3 (F1 de até 0,92) ficam muito abaixo da árvore única. O ganho depende de escolher bem o modelo base e a complexidade. Os ensembles também custam mais: a busca levou 5,7 s (RF) e 6,5 s (AdaBoost), contra 2,0 s da árvore, e perdem a leitura direta das regras.

**(c) Como o pré-processamento influenciou KNN e SVM?** A tabela `parte1_escalonamento.csv` mostra o melhor F1 de cada modelo por tipo de escalonamento:

| Modelo | Nenhum | Padronização | Min-max |
|---|---|---|---|
| KNN | 0,9773 | 0,9680 | **0,9812** |
| SVM | **0,9858** | 0,9857 | (não testado) |

No **KNN**, ao contrário do que se espera, a padronização foi a **pior** opção, e a diferença aumenta com k (com k = 31: 0,91 com padronização contra 0,95 sem escalonamento). O motivo está na forma como cada escalonamento pesa os atributos na distância:

- **Sem escalonamento**, a distância é dominada por chuva, K e P, que têm as maiores escalas e por acaso estão entre os atributos mais informativos (seção 2.4).
- **A padronização** dá o mesmo peso a todos os atributos, inclusive pH e temperatura, que são pouco informativos e por isso funcionam como ruído na vizinhança.
- **O min-max** divide cada atributo pela sua amplitude. pH e temperatura têm amplitude grande em relação ao desvio-padrão (cerca de 8,4 e 6,9 desvios, contra cerca de 4 em N, P, K e umidade) por causa das caudas. Por isso o min-max reduz o peso justamente desses dois atributos, e foi a melhor opção.

Ou seja, o escalonamento muda quais atributos importam na distância. Não basta aplicar um escalonamento por padrão: é preciso escolhê-lo pela validação.

No **SVM**, o efeito depende do kernel:

- **Kernel linear:** os dois casos empatam no melhor C (0,9858 e 0,9857). Sem escalonamento, porém, o ajuste foi cerca de 3 vezes mais lento (0,061 s contra 0,021 s por ajuste), porque o otimizador converge devagar com atributos de escalas tão diferentes. O melhor C também muda: com C = 0,1, o modelo sem escala tem 0,984 e o padronizado 0,974. Isso acontece porque a escala dos atributos altera, na prática, o grau de regularização.
- **Kernel RBF:** sem escalonamento e com gamma fixo em 1, o F1 cai para 0,09 a 0,11, conforme o C. As distâncias em unidades originais são enormes, o kernel exp(−gamma·d²) fica perto de zero para quase todos os pares, e o modelo vira praticamente uma tabela de vetores de suporte. A opção `gamma='scale'` compensa em parte, porque divide pela variância dos dados.

**(d) Que limitações dos dados e da metodologia permanecem?**

- **Dados:** a base é aumentada a partir de dados agregados da Índia, sem as fontes originais citadas, e tem classes perfeitamente balanceadas. Não sabemos se cada linha corresponde a uma medição real, e as faixas estreitas por cultura tornam a tarefa mais fácil do que em campo. Não há informação de região nem de data, então não foi possível validar por grupo ou por período, que seria o teste realista de generalização.
- **Teto de desempenho:** todos os modelos passam de 0,97, e as diferenças entre os melhores (0,986 a 0,994 na validação cruzada) são da ordem do desvio entre folds. Uma única divisão 80/20 com 440 amostras de teste dá resolução de 0,23 ponto percentual por erro. Não fizemos testes estatísticos nem validação cruzada repetida, então a ordem entre SVM, AdaBoost e Random Forest não é conclusiva.
- **Busca:** as grades são finitas e o mesmo F1 de validação foi usado para escolher entre dezenas de combinações. Isso deixa as médias de validação cruzada do melhor modelo levemente otimistas, e o teste existe justamente para medir isso. O custo computacional não entrou no critério de escolha.

---

## 3.x Sistema Imunológico Artificial: CLONALG

Implementamos o CLONALG na versão para otimização de de Castro e Von Zuben (2002), em `src/optimization/immune.py`, usando só NumPy. A interface é a mesma do AG e do PSO, `run(problem, budget, seed)`, e o algoritmo só acessa o problema por `problem.evaluate(x)`. Assim ele resolve o mesmo problema, com as mesmas instâncias e a mesma função objetivo dos outros dois métodos.

**Anticorpo e decodificação.** Cada anticorpo é o vetor comum [log10(C), log10(gamma), k]. O CLONALG trata o kernel como variável discreta: a terceira posição fica sempre no centro do intervalo de um kernel (0,5 = linear, 1,5 = RBF, 2,5 = sigmoide), e a função comum `decode` a converte sem ambiguidade. A população inicial é sorteada de forma uniforme: C e gamma uniformes em escala log, e o kernel com probabilidade 1/3 para cada.

**Afinidade.** A afinidade é o fitness comum, F1 macro − violação, a maximizar. Para dosar a hipermutação ela é convertida na posição do anticorpo no ranking da população, escalada em [0, 1] (1 para o melhor e 0 para o pior). Essa transformação é monótona e não altera o objetivo: o melhor anticorpo é relatado com o F1 original, a fração de vetores de suporte e a viabilidade, na mesma escala do AG e do PSO.

**Ciclo de uma geração:**

1. **Seleção:** os 5 melhores dos 10 anticorpos.
2. **Clonagem proporcional à afinidade:** o anticorpo na posição i gera round(β·N/i) clones, com β = 1 e N = 10. Isso dá 10, 5, 3, 2 e 2 clones, ou 22 por geração.
3. **Hipermutação inversamente proporcional à afinidade:** a taxa é α = exp(−ρ·a), com ρ = 2 e a sendo a afinidade por ranking. Cada clone recebe:
   - um passo gaussiano em log10(C) e log10(gamma), com desvio α·0,25·5 décadas (≈ 0,17 década para o melhor anticorpo e 1,25 década para o pior);
   - com probabilidade 0,5·α, a troca do kernel por outro e um novo sorteio de log10(gamma).
4. **Reparo:** todo clone passa pela função comum `repair`, que leva cada variável ao limite mais próximo. Assim C, gamma e o kernel são sempre válidos.
5. **Atualização:** a nova população são os 10 melhores entre pais e clones, o que funciona como elitismo: o melhor anticorpo nunca se perde.
6. **Renovação:** os 2 piores anticorpos são trocados por anticorpos aleatórios, para manter a diversidade.

**Restrições e viabilidade.** Há dois tipos de restrição, tratados de forma diferente:

- **Limites das variáveis:** são garantidos por construção, com o reparo em todo clone e anticorpos novos sorteados já dentro dos limites.
- **Restrição de complexidade** (no máximo 50% do treino como vetores de suporte): não é reparada, porque não há um reparo direto que a garanta. Ela entra na penalização comum do avaliador (F1 − violação), igual para os três métodos. A clonagem favorece os anticorpos viáveis, já que uma violação de 0,1 custa tanto quanto 0,1 de F1. O F1 original e a viabilidade de cada solução são relatados separadamente.

**Parada e contagem de avaliações.** O critério de parada é o orçamento de 200 avaliações, comum aos três métodos. Toda chamada ao avaliador conta, seja da população inicial, de um clone ou de um anticorpo novo. Quando o orçamento acaba, o algoritmo para no meio da geração. São 10 avaliações iniciais e 24 por geração, ou seja, 7 gerações completas e 22 avaliações da oitava. A função devolve o melhor vetor, o seu `Result` e o melhor fitness após cada avaliação, que é a curva de convergência.

**Escolha dos parâmetros e testes preliminares.** Os parâmetros foram calibrados só na instância clima e com sementes **diferentes das usadas nos experimentos**: 101 a 120 (as sementes oficiais são 1 a 10). Como o avaliador usa só a validação cruzada no treino, o teste não participou dessa calibração. A primeira versão normalizava a afinidade por mín–máx, usava ρ = 3 e mantinha o gamma na troca de kernel. Ela teve dois problemas:

- **Mín–máx:** um único anticorpo muito penalizado (por exemplo, fitness 0,3) deixava todos os outros com afinidade perto de 1. Todos recebiam mutações mínimas, e a busca ficava local cedo demais.
- **Gamma "adormecido":** o kernel linear ignora gamma, então o valor guardado num anticorpo linear nunca passou por seleção. Ao trocar para RBF, o clone herdava um gamma arbitrário (por exemplo, 10⁻³·⁸), quase sempre ruim, e a troca era rejeitada. Em 2 das 20 sementes de calibração, a população ficou presa num kernel linear com F1 de 0,83.

Trocar pela afinidade por ranking com ρ = 2 e sortear um novo gamma na troca de kernel resolveu os dois problemas:

| Variante (clima, sementes 101–120, 200 avaliações) | F1 final médio | Desvio-padrão | Pior execução | Melhor após 100 avaliações |
|---|---|---|---|---|
| mín–máx, ρ = 3, gamma herdado | 0,8967 | 0,0230 | 0,8300 | 0,8802 |
| ranking, ρ = 2, gamma herdado | 0,9027 | 0,0171 | 0,8304 | 0,9007 |
| **ranking, ρ = 2, novo gamma (adotada)** | **0,9064** | **0,0019** | **0,9027** | **0,9042** |

Os demais parâmetros (N = 10, 5 selecionados, β = 1, passo de 0,25 da largura, troca de kernel com até 0,5 de probabilidade, 2 anticorpos novos por geração) foram fixados por um critério de orçamento. Com só 200 avaliações, uma população pequena permite cerca de 8 gerações. Uma população maior gastaria quase todo o orçamento na inicialização e viraria uma busca aleatória.

**Validação.** Os testes em `tests/test_immune.py` usam um problema quadrático controlado, com ótimo conhecido em log10(C) = 1, log10(gamma) = −2 e kernel RBF, além de uma região inviável conhecida. Eles verificam que:

- o algoritmo faz exatamente o número de avaliações do orçamento e o histórico nunca piora;
- a mesma semente reproduz o mesmo resultado;
- a hipermutação nunca sai dos limites;
- a afinidade por ranking está correta;
- com 200 avaliações, o algoritmo chega perto do ótimo conhecido e devolve uma solução viável.

Um teste a mais roda 12 avaliações no SVM de verdade.

**Resultados na rodada oficial** (sementes 1 a 10, 200 avaliações; comparação completa com AG e PSO na seção 4). Todas as 20 execuções do CLONALG terminaram com soluções viáveis.

| Instância | Método | Melhor | Média ± DP | Pior | Kernel encontrado |
|---|---|---|---|---|---|
| completa | CLONALG | 0,9868 | 0,9863 ± 0,0003 | 0,9857 | linear (8), RBF (2) |
| completa | busca aleatória | 0,9868 | 0,9863 ± 0,0004 | 0,9857 | linear (5), RBF (5) |
| clima | CLONALG | 0,9084 | 0,9053 ± 0,0019 | 0,9033 | RBF (10) |
| clima | busca aleatória | 0,9078 | 0,9036 ± 0,0029 | 0,8998 | RBF (10) |

- **Instância completa:** o F1 satura perto de 0,986, e o CLONALG empata com a busca aleatória e com os outros métodos. Várias combinações chegam ao mesmo F1: kernel linear com C entre 11 e 52 (8 execuções) ou RBF com C entre 730 e 1000 e gamma ≈ 0,003 (2 execuções).
- **Instância clima:** a média do CLONALG (0,9053) fica acima da busca aleatória (0,9036), com desvio menor (0,0019 contra 0,0029), mas a diferença **não é estatisticamente significativa** (Mann-Whitney com Holm, p = 0,28). O CLONALG também ficou abaixo do AG (0,9067) e do PSO (0,9073).
  - As melhores execuções (F1 de 0,906 a 0,908) usam C alto (de 230 a 1000) e gamma de 0,12 a 0,27, com 36% a 39% de vetores de suporte. É a mesma região encontrada pelo AG e pelo PSO.
  - As piores (0,903) ficaram presas num ótimo local com C baixo (de 8 a 37) e gamma perto de 1, mais perto do limite de 50% de vetores de suporte (de 43% a 47%).
- **Convergência:** o CLONALG começa atrás, porque tem 10 anticorpos iniciais contra 20 indivíduos dos outros métodos. Ele alcança a busca aleatória perto de 70 avaliações e melhora pouco depois de 100.

**Por que o CLONALG ficou atrás do AG e do PSO.** O orçamento pequeno obrigou a usar uma população de 10. Com isso, 22 dos 24 candidatos de cada geração são clones de só 5 anticorpos. Quando uma execução encontra cedo o ótimo local de C baixo, a clonagem concentra o esforço ali, e os 2 anticorpos aleatórios por geração raramente bastam para sair. O CLONALG também não tem recombinação: o AG consegue juntar um bom C de um pai com um bom gamma de outro. A calibração corrigiu o travamento no kernel linear, mas não esse ótimo local dentro do RBF.

Duas melhorias naturais seriam uma população maior ou mais anticorpos aleatórios por geração (por exemplo, N = 20 e d = 4). Não as testamos depois da rodada oficial para não ajustar o método nas sementes de avaliação.
