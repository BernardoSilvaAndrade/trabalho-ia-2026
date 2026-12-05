# Crop Recommendation Dataset

- **Origem:** https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
- **Autoria:** Atharva Ingle (Kaggle, versão 1, publicada em 19/12/2020)
- **Licença:** Apache 2.0, que permite redistribuir o arquivo; por isso o CSV está em `raw/`
- **Coleta dos dados:** segundo o autor, a base foi construída "aumentando" bases públicas da Índia de chuva, clima e fertilizantes. As fontes originais não são citadas
- **Tamanho:** 2200 amostras, sem valores ausentes nem linhas duplicadas
- **Alvo:** `label`, a cultura recomendada (22 classes com 100 amostras cada)

| Atributo | Significado |
|---|---|
| N, P, K | razão de nitrogênio, fósforo e potássio no solo |
| temperature | temperatura (°C) |
| humidity | umidade relativa do ar (%) |
| ph | pH do solo |
| rainfall | chuva (mm) |

Por ser uma base aumentada, cada linha não é uma fazenda real medida. O equilíbrio exato entre as classes indica que a base foi montada, e não colhida diretamente em campo. Isso limita a generalização dos resultados.
