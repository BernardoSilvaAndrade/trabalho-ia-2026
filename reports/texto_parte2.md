# Texto da Parte 2 para o relatório

Seções da Parte 2 (formulação, AG, PSO) e dos experimentos. A seção do CLONALG está em `reports/texto_bernardo.md`. Os números vêm de `python -m src.optimization.experiment --jobs 8` (tabelas em `results/tables/`, figuras em `results/figures/`).

---

## 3. Parte 2: computação natural

### 3.1 Problema escolhido

Escolhemos o **problema 11** da lista oficial: *"Otimização de hiperparâmetros de um SVM (C, gamma, kernel) via AG"*. O objetivo proposto na lista é maximizar o F1 em validação cruzada, com a representação comum "vetor real log(C), log(gamma) e código de kernel". O SVM é treinado na mesma base da Parte 1. Assim reaproveitamos a divisão treino/teste e o conhecimento da base, e o teste continua reservado para a avaliação final.

O enunciado classifica o tema 11 como de esforço moderado. O custo de cada avaliação, porém, é alto: cada avaliação treina 5 SVMs, uma por fold. Por isso medimos o tempo de avaliação antes de fixar o espaço de busca, com o script `scripts/medir_tempo.py`. O kernel polinomial chegou a levar 206 s numa única avaliação e foi excluído. Isso deixa o orçamento de 200 avaliações por execução viável: com os três kernels restantes, uma avaliação leva de 0,1 s a 1,0 s (medido nos 12 cantos do espaço de busca de cada instância).

### 3.2 Formulação

**(i) Variáveis de decisão e domínio:**

| Variável | Domínio | Escala |
|---|---|---|
| C (regularização) | [10⁻², 10³] | logarítmica: x₁ = log10(C) ∈ [−2, 3] |
| gamma (alcance do kernel) | [10⁻⁴, 10¹] | logarítmica: x₂ = log10(gamma) ∈ [−4, 1] |
| kernel | {linear, RBF, sigmoide} | categórica: x₃ ∈ [0, 3), kernel = ⌊x₃⌋ |

A escala logarítmica faz a busca dar o mesmo peso a cada ordem de grandeza. É a escala usual para C e gamma, cujo efeito é multiplicativo. O kernel linear ignora gamma: nele, x₂ não altera o modelo, como verifica o teste `test_kernel_linear_ignora_gamma`.

**(ii) Solução candidata e representação.** Um candidato é o vetor real x = (x₁, x₂, x₃). A função `decode` (em `problem.py`) o converte, sem ambiguidade, nos hiperparâmetros do `SVC`: C = 10^x₁, gamma = 10^x₂ e kernel = KERNELS[⌊x₃⌋]. Cada kernel ocupa um intervalo de largura 1, então uma amostra uniforme escolhe cada kernel com probabilidade 1/3.

**(iii) Função objetivo (maximização).** O objetivo é o F1 macro médio em validação cruzada estratificada de 5 folds, só no conjunto de treino (1760 amostras, semente 42). O modelo é `Pipeline(StandardScaler, SVC(decode(x)))`, e o escalonador é ajustado dentro de cada fold.

**(iv) Restrição.** A restrição limita a complexidade do modelo. Seja s(x) a fração média de amostras de treino que são vetores de suporte, calculada nos 5 folds. Uma solução é **viável** se s(x) ≤ 0,50. Um SVM que usa mais da metade do treino como vetores de suporte está praticamente memorizando os dados: é caro para prever e costuma indicar C pequeno demais ou gamma inadequado. A violação é v(x) = max(0, s(x) − 0,50).

Os três métodos maximizam o mesmo fitness penalizado, **f(x) = F1(x) − v(x)**, com peso 1. Como F1 e s variam ambos em [0, 1], cada ponto percentual acima do limite custa um ponto percentual de F1. O F1 original, s(x) e a viabilidade são sempre relatados separadamente do fitness.

**Reparo.** Os limites das variáveis são garantidos pelo reparo `repair`, que leva cada coordenada ao limite mais próximo. O limite superior de x₃ é 3 − 10⁻⁹, para que ⌊x₃⌋ seja sempre um kernel válido. A restrição de vetores de suporte não tem reparo direto e é tratada só pela penalização. Ela é igual nos três métodos, então nenhum algoritmo resolve um problema diferente.

**(v) Instâncias e parada.** Usamos duas instâncias, definidas antes dos experimentos:

| Instância | Atributos usados | Por quê |
|---|---|---|
| completa | os 7 atributos | é o problema natural |
| clima | temperatura, umidade e chuva | nos testes preliminares, a instância completa satura perto de F1 = 0,986, com muitas soluções empatadas; com só 3 atributos o problema fica mais difícil e as diferenças entre métodos aparecem |

O critério de parada é um **orçamento de 200 avaliações** da função objetivo por execução. Toda chamada ao avaliador conta, incluindo a população inicial.

**Verificabilidade.** O avaliador `SVMProblem.evaluate` devolve o F1, s(x), v(x), a viabilidade e o fitness, e conta as próprias avaliações. Os testes em `tests/test_problem.py` verificam:

- uma solução sabidamente viável: kernel linear com C = 10, F1 > 0,95 e viável;
- uma solução inválida: RBF com C e gamma mínimos, em que 100% do treino vira vetor de suporte;
- o reparo de um vetor muito fora dos limites e a decodificação dos extremos;
- a reexecução com o mesmo vetor, que dá o mesmo resultado;
- um **avaliador independente**, que recalcula F1 e s(x) fold a fold sem usar `SVMProblem` e confere os valores.

### 3.3 Algoritmo Genético (`src/optimization/genetic.py`)

**Codificação e inicialização.** O cromossomo é o próprio vetor real (x₁, x₂, x₃). Ele tem dois genes contínuos e um gene de kernel, que só muda pela mutação de troca. A população inicial tem 20 indivíduos sorteados uniformemente nos limites.

**Seleção.** É feita por torneio de 3: a pressão é moderada e não depende da escala do fitness, o que importa porque o fitness penalizado pode ficar negativo.

**Cruzamento** (probabilidade 0,9):

- nos genes contínuos, **BLX-α** com α = 0,5: o filho é sorteado no intervalo entre os pais, ampliado em 50% para cada lado, o que permite explorar além dos pais;
- o gene de kernel é **herdado inteiro de um dos pais**, com probabilidade 1/2 para cada um. Recombinar códigos de kernel não faz sentido: a média entre linear e sigmoide não é um RBF.

**Mutação:**

- cada gene contínuo sofre, com probabilidade 0,3, uma perturbação gaussiana com desvio de 10% da amplitude, ou seja, 0,5 década;
- com probabilidade 0,15, o kernel é trocado por um dos outros dois, numa posição aleatória dentro do intervalo do novo kernel.

O filho passa pelo reparo antes de ser avaliado.

**Substituição e elitismo.** A substituição é geracional com elitismo de 2: os 2 melhores passam para a próxima geração sem reavaliação, e os outros 18 lugares são preenchidos por filhos.

**Orçamento.** São 20 avaliações iniciais e 18 por geração, ou seja, exatamente 10 gerações em 200 avaliações. O elitismo não gasta avaliações.

**Justificativa dos parâmetros.** Com só 200 avaliações, uma população de 20 equilibra diversidade inicial e número de gerações: uma população de 50 deixaria só 3 gerações. A taxa de cruzamento alta (0,9) e a mutação relativamente forte (0,3 por gene) mantêm a exploração num número pequeno de gerações. A troca de kernel é mais rara (0,15) porque muda o modelo de forma drástica.

### 3.4 Inteligência de enxame: PSO (`src/optimization/swarm.py`)

**Por que PSO e não ACO.** O problema tem duas variáveis contínuas e uma categórica com só 3 valores. Não há sequência ou caminho a construir, que é o tipo de problema em que a ACO é natural. O PSO trabalha diretamente no espaço real (log C, log gamma) e é a adaptação proposta na lista ("PSO misto com discretização do kernel").

**Posição, velocidade e limites:**

- cada uma das 20 partículas tem posição x ∈ ℝ³ (o próprio candidato) e velocidade v ∈ ℝ³;
- as velocidades iniciais são uniformes em ±v_max, com v_max igual a 20% da amplitude de cada coordenada;
- atualização de cada coordenada: v ← w·v + c₁·r₁·(pbest − x) + c₂·r₂·(gbest − x), com r₁ e r₂ uniformes em [0, 1], c₁ = c₂ = 1,5 e v limitada a ±v_max;
- nova posição: x ← repair(x + v).

**Componentes individual e coletivo.** pbest é a melhor posição visitada pela partícula e gbest é a melhor do enxame (topologia global). Os pesos iguais (1,5) equilibram a memória individual e a atração pelo melhor global.

**Inércia.** A inércia w cai linearmente de 0,9 para 0,4 ao longo das iterações. O enxame começa explorando e termina refinando.

**Limites.** O reparo traz de volta a posição que sai do domínio. Nessa coordenada, a velocidade é zerada, para que a partícula não continue "empurrando" a parede nas iterações seguintes.

**Adaptação da variável discreta.** A terceira coordenada é contínua durante o voo e só é discretizada na avaliação, por ⌊x₃⌋. Isso não é um simples arredondamento sem análise, por quatro motivos:

1. **Validade:** o reparo mantém x₃ ∈ [0, 3), então qualquer posição decodifica num kernel válido, e a decodificação é a mesma dos outros métodos.
2. **Sentido do movimento:** a velocidade em x₃ mede a "atração" da partícula pelo kernel do seu pbest e do gbest. Se os dois usam RBF (x₃ ∈ [1, 2)), a partícula é puxada para esse intervalo.
3. **Limitação reconhecida:** a ordem linear < RBF < sigmoide é artificial. Uma partícula que vai de linear para sigmoide passa necessariamente pelo RBF, e há uma "distância" entre kernels que não existe no problema. Com só 3 kernels, o efeito é pequeno: o RBF, que está no meio, é justamente o kernel que costuma ser o melhor.
4. **Restrição:** a decodificação não trata a restrição de vetores de suporte. Ela é tratada pela penalização comum, como nos outros métodos.

**Orçamento.** Cada iteração avalia as 20 partículas. A inicialização conta como a primeira iteração, então são 10 iterações em 200 avaliações. Esse número de iterações é pequeno para o PSO, e é uma limitação imposta pelo orçamento comum: um enxame menor teria mais iterações, mas cobriria menos o espaço no início.

### 3.5 Sistema Imunológico Artificial: CLONALG

Ver a seção correspondente em `reports/texto_bernardo.md`.

---

## 4. Experimentos

### 4.1 Ambiente e protocolo

| Item | Valor |
|---|---|
| Hardware | AMD Ryzen 5 5600GT (6 núcleos, 12 threads), 16 GB de RAM |
| Software | Linux 7.0, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2 (`results/ambiente.txt`) |
| Orçamento | 200 avaliações da função objetivo por execução, contando a inicialização |
| Repetições | 10 execuções independentes por método e instância, sementes 1 a 10 (as mesmas para todos os métodos) |
| Instâncias | completa (7 atributos) e clima (3 atributos), definidas antes dos experimentos |
| Referência | busca aleatória uniforme com o mesmo orçamento |
| Paralelismo | 8 execuções ao mesmo tempo (`--jobs 8`); cada execução é sequencial |

O orçamento, as sementes e as instâncias foram fixados antes da rodada oficial. Os parâmetros do AG e do PSO não foram ajustados depois dela. Os do CLONALG foram calibrados antes, com as sementes 101 a 120 (seção 3.5).

AG, PSO e busca aleatória sorteiam a população inicial com o mesmo gerador e a mesma semente, então suas 20 primeiras avaliações são idênticas. Isso funciona como um controle de números aleatórios comuns: as diferenças entre esses três métodos vêm só dos operadores. O CLONALG começa com 10 anticorpos sorteados de outra forma.

O F1 no **teste** da melhor solução de cada execução foi calculado só depois da otimização, treinando o SVM em todo o treino. Ele não influenciou nenhum método.

### 4.2 Resultados

Os valores são do fitness final, F1 macro − violação, nas 10 execuções. Como todas as soluções finais foram viáveis, nelas o fitness é igual ao F1 de validação cruzada. O tempo é a média por execução, medido com 8 execuções em paralelo.

**Instância completa** (`results/tables/resumo_completa.csv`):

| Método | Melhor | Média ± DP | Mediana | Pior | Viáveis | Avaliações | Tempo (s) | F1 no teste |
|---|---|---|---|---|---|---|---|---|
| Busca aleatória | 0,9868 | 0,9863 ± 0,0004 | 0,9863 | 0,9857 | 10/10 | 200 | 67,1 | 0,9897 ± 0,0019 |
| AG | 0,9868 | 0,9865 ± 0,0003 | 0,9863 | 0,9863 | 10/10 | 200 | 38,9 | 0,9886 ± 0,0000 |
| PSO | 0,9868 | 0,9864 ± 0,0002 | 0,9863 | 0,9863 | 10/10 | 200 | 37,8 | 0,9888 ± 0,0007 |
| CLONALG | 0,9868 | 0,9863 ± 0,0003 | 0,9863 | 0,9857 | 10/10 | 200 | 34,9 | 0,9886 ± 0,0000 |

**Instância clima** (`results/tables/resumo_clima.csv`):

| Método | Melhor | Média ± DP | Mediana | Pior | Viáveis | Avaliações | Tempo (s) | F1 no teste |
|---|---|---|---|---|---|---|---|---|
| Busca aleatória | 0,9078 | 0,9036 ± 0,0029 | 0,9048 | 0,8998 | 10/10 | 200 | 76,9 | 0,9123 ± 0,0048 |
| AG | 0,9084 | 0,9067 ± 0,0008 | 0,9065 | 0,9059 | 10/10 | 200 | 57,3 | 0,9126 ± 0,0038 |
| **PSO** | 0,9084 | **0,9073 ± 0,0009** | **0,9073** | 0,9050 | 10/10 | 200 | 46,7 | 0,9132 ± 0,0020 |
| CLONALG | 0,9084 | 0,9053 ± 0,0019 | 0,9050 | 0,9033 | 10/10 | 200 | 50,1 | 0,9100 ± 0,0051 |

**Testes estatísticos.** Usamos o teste de Mann-Whitney bilateral no fitness final de cada par de métodos, com correção de Holm para as 6 comparações (`results/tables/estatistica_*.csv`):

- **Completa:** nenhuma diferença é significativa (p de Holm ≥ 0,99 em todos os pares).
- **Clima:** AG e PSO superam a busca aleatória (p de Holm = 0,014 e 0,013). O CLONALG não se distingue da busca aleatória (p = 0,28). Entre os três métodos, nenhuma diferença é significativa a 5%. A mais próxima é PSO × CLONALG (p = 0,056), seguida de AG × PSO (p = 0,18).

### 4.3 Convergência

As figuras `results/figures/convergencia_<instância>.png` mostram a média ± 1 desvio-padrão do melhor fitness em função do número de avaliações. O painel da direita amplia o trecho a partir da avaliação 20. Médias da instância clima em alguns pontos:

| Avaliações | Busca aleatória | AG | PSO | CLONALG |
|---|---|---|---|---|
| 20 | 0,8896 | 0,8896 | 0,8896 | 0,8650 |
| 50 | 0,9005 | 0,8933 | **0,9036** | 0,8972 |
| 100 | 0,9029 | **0,9057** | 0,9052 | 0,9044 |
| 200 | 0,9036 | 0,9067 | **0,9073** | 0,9053 |

- **PSO:** é o mais rápido. Já na segunda iteração (avaliações 21 a 40) as partículas são atraídas para a região do melhor global, e o PSO lidera durante quase toda a execução.
- **AG:** fica abaixo da busca aleatória até cerca de 55 avaliações, porque as primeiras gerações misturam pais ainda ruins. Depois disso o cruzamento BLX-α encontra a faixa boa de C e gamma e o AG passa à frente.
- **CLONALG:** começa pior, porque tem só 10 anticorpos iniciais contra 20 dos outros. Ele alcança a busca aleatória perto de 70 avaliações, mas melhora pouco depois de 100.
- **Busca aleatória:** praticamente para de melhorar depois de 75 avaliações.
- **Completa:** todas as curvas passam de 0,985 em 50 avaliações, e a diferença final entre as médias dos métodos é de no máximo 0,0002.

Os boxplots (`results/figures/boxplot_<instância>.png`) mostram a dispersão final. Na clima, AG e PSO têm caixas estreitas (IQR de 0,0003 e 0,0007). Já a busca aleatória (IQR de 0,0047) e o CLONALG (0,0034) variam bem mais.

### 4.4 Viabilidade e variabilidade

**Viabilidade.** Todas as 80 soluções finais são viáveis. A restrição corta boa parte do espaço de busca: na clima, 10 dos 12 cantos do espaço medidos por `scripts/medir_tempo.py` são inviáveis, com 58% a 100% do treino como vetores de suporte (todos os cantos com C mínimo e todos os de kernel sigmoide). Mas a restrição não é ativa no ótimo. As melhores soluções usam de 36% a 40% de vetores de suporte, abaixo do limite de 50%. A penalização, portanto, afastou os métodos das regiões inviáveis sem distorcer o ótimo.

**Soluções encontradas:**

- **Clima:** todas as execuções, de todos os métodos, terminaram com kernel RBF. AG e PSO convergiram para C alto (de 129 a 1000, medianas de 385 e 299) e gamma entre 0,11 e 0,51. O CLONALG teve execuções com C baixo (mínimo de 7,9) e gamma perto de 1, região que é um ótimo local com F1 de cerca de 0,903 e 43% a 47% de vetores de suporte.
- **Completa:** há um platô de soluções equivalentes, todas com F1 entre 0,9857 e 0,9868: kernel linear com C de 11 a 52, ou RBF com várias combinações de C (de 1,4 a 1000) e gamma (de 0,0025 a 0,96). A escolha entre linear e RBF variou de execução para execução.

**Variabilidade.** O desvio-padrão do PSO e do AG na clima (cerca de 0,001) é um terço do da busca aleatória (0,003). Os métodos guiados são, portanto, mais **robustos**: entregam quase sempre a mesma qualidade, enquanto a busca aleatória depende da sorte.

### 4.5 Esforço computacional

Todos os métodos usaram exatamente 200 avaliações. A comparação por avaliações é, portanto, justa. O **tempo** variou bastante, e a busca aleatória foi a mais lenta: 77 s por execução na clima e 67 s na completa, contra 35 a 57 s dos métodos guiados. O custo de uma avaliação depende da região do espaço: um SVM com muitos vetores de suporte, ou um kernel linear com C alto, demora mais para treinar (de 0,1 s a 1,0 s por avaliação). A busca aleatória continua sorteando essas regiões caras até o fim, e os métodos guiados concentram as avaliações em regiões boas e mais baratas.

Os tempos foram medidos com 8 execuções em paralelo, que disputam a CPU e a memória. Por isso eles servem para comparar os métodos entre si, mas não como tempo absoluto de uma execução isolada. O custo dos operadores (seleção, cruzamento, clonagem, atualização de velocidade) é desprezível perto do custo de treinar 5 SVMs por avaliação.

### 4.6 Discussão

- **Qual método funcionou melhor?** Na instância difícil (clima), o **PSO** teve a maior média e mediana e convergiu mais rápido. O **AG** ficou muito próximo, e os dois superam a busca aleatória com significância estatística. O **CLONALG** foi o mais fraco dos três. Ele não se distinguiu da busca aleatória e quase perdeu do PSO (p = 0,056). Na instância completa, o problema é fácil demais com 200 avaliações e todos os métodos empatam.
- **Por que o CLONALG ficou atrás?** São três motivos combinados, todos consequência de adaptar o CLONALG a um orçamento tão pequeno:
  1. população de só 10 anticorpos, contra 20 indivíduos ou partículas, o que dá menos diversidade inicial;
  2. 22 dos 24 candidatos de cada geração são clones de 5 anticorpos, então uma execução que encontra cedo o ótimo local de C baixo e gamma perto de 1 fica refinando essa região;
  3. não há recombinação entre anticorpos: o AG, ao contrário, junta o C de um pai com o gamma de outro, o que ajuda neste problema em que C e gamma precisam ser ajustados juntos.
  
  A calibração nas sementes 101 a 120 corrigiu o travamento no kernel linear, mas não esse ótimo local dentro do RBF. Aumentar a população ou o número de anticorpos novos por geração são melhorias naturais, que não testamos para não ajustar o método nas sementes oficiais.
- **Generalização.** No teste, as diferenças somem. Na clima, o F1 médio no teste vai de 0,910 (CLONALG) a 0,913 (PSO), com desvios de 0,002 a 0,005. Na completa, de 0,9886 a 0,9897. Ou seja, melhorias de 0,003 no F1 de validação cruzada estão dentro do ruído de um teste com 440 amostras. A solução da instância completa coincide com a da Parte 1, em que o SVM linear com C = 10 teve 0,9886 no teste.
- **Limitações:**
  - o orçamento de 200 avaliações limita as meta-heurísticas a cerca de 10 gerações ou iterações;
  - a instância completa saturou e não discrimina os métodos;
  - os tempos foram medidos em paralelo;
  - as 10 repetições dão pouco poder estatístico para diferenças de 0,001;
  - a busca aleatória é uma referência forte num espaço de só 3 dimensões, em que uma amostra de 200 pontos já cobre bem o espaço.
