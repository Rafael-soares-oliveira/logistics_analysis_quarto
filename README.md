# 📊 DataCo Smart Supply Chain - Análise de Causa Raiz de Atrasos

![Python](https://img.shields.io/badge/Python-3.14%2B-blue?logo=Python)
![XGBoost](https://img.shields.io/badge/XGBoost-blue?logo=XGBoost)
![Optuna](https://img.shields.io/badge/Optuna-blue?logo=Optuna)
![SHAP](https://img.shields.io/badge/SHAP-blue?logo=SHAP)
![Quarto](https://img.shields.io/badge/Quarto-blue?logo=Quarto)

> Análise end-to-end orientada a stakeholders para identificar, quantificar e explicar os principais fatores de atraso logístico no dataset DataCo Smart Supply Chain.

---

## Visão Geral

Este projeto investiga **por que pedidos atrasam** em uma cadeia de suprimentos global com dados de múltiplos mercados, modais de envio e categorias de produto. O resultado final é um relatório interativo gerado com **Quarto**, destinado à apresentação para stakeholders não-técnicos, com suporte estatístico rigorosos e explicabilidade de modelo via **SHAP**.

A análise responde às perguntas:

- Quais modais de envio, mercados e departamentos acumulam mais atrasos?
- Os atrasos diferem estatisticamente entre grupos - ou são ruído?
- Quais fatores causam e predizem atrasos (e com qual magnitude)?
- Qual é o perfil de risco de um pedido individual?

---

## Stack Tecnológica

| Camada | Tecnologia |
| --- | ---- |
| Transformação de dados | [Polars](https://docs.pola.rs/) >= 1.4 |
| Modelagem preditiva | [XGBoost](https://xgboost.readthedocs.io/en/latest/) >= 3.2 |
| Otimização de hiperparâmetros | [Optuna](https://optuna.readthedocs.io/en/stable/) >= 3.2 |
| Explicabilidade | [SHAP](https://shap.readthedocs.io) >= 0.51 (TreeSHAP via `pred_contribs`) |
| Visualizações | [Plotly](https://plotly.com/python) >= 6.7 (gráficos interativos) |
| Relatório | [Quarto](https://quarto.org) >= 1.x (HTML publicável) |
| Tabelas | [Great Tables](https://posit-dev.github.io/great-tables/) >= 0.21 |
| Tipagem e linting | `ty`, `ruff` |

---

## Estrutura do Projeto

```
.
├── data/
│   └── DataCoSupplyChainDataset.csv   # Dataset original via Kaggle
├── docs/                              # Relatório HTML gerado pelo Quarto
├── model/
│   └── YYYY_MM_DD_dataco/
│       ├── model.ubf                  # Modelo XGBoost serializado (formato nativo)
│       ├── X_test.parquet             # Conjunto de teste
│       ├── metadata.json              # Hiperparâmetros e métricas de avaliação
│       └── result_bundle.joblib       # ModelResult completo (dataclass)
│
├── src/
│   ├── __init__.py                    # Exportações do pacote
│   ├── data_loader.py                 # Carregamento e pré-processamento
│   ├── eda.py                         # Funções de análise exploratória
│   ├── hypothesis.py                  # Testes estatísticos não-paramétricos
│   ├── modeling.py                    # Pipeline de modelagem e SHAP
│   └── project_types.py               # Dataclasses compartilhadas (ModelResult)
│
├── report/
│   ├── report.qmd                     # Relatório Quarto principal
│   ├── _quarto.yml                    # Configuração do projeto Quarto
│   └── custom.scss                    # Estilos customizados (tema cosmo)
│
└── pyproject.toml                     # Dependências e configuração de tooling
```

---

## Módulos

### `data_loader.py`

Carrega o CSV com encoding `iso-8859-1`, renomeia colunas para snake_case, realiza parsing de datas e engenharia de features básicas.

Retorna uma `pl.LazyFrame`, o número de linhas e colunas do dataset limpo.

**Features derivadas no carregamento:**
- `shipping_delay_days`: diferença entre dias reais e dias programados de envio
- `late_delivery_risk`: flag booleana de risco de atraso

---

### `eda.py`

Funções de análise exploratória que retornam `pl.DataFrame` prontos para plotagem ou exibição em tabelas.

| Função | Descrição |
| --- | --- |
| `executive_metrics(df)` | KPIs de alto nível: total de pedidos, taxa de atraso, receita em risco, pior modal e mercado |
| `late_by_shipping_mode(df)` | Taxa de atraso por modal de envio |
| `late_by_market(df)` | Taxa de atraso por mercado geográfico |
| `late_by_department(df)` | Taxa de atraso por departamento |
| `late_by_category(df, top_n)` | Top N categorias de produto com maior taxa de atraso |
| `monthly_late_rate(df)` | Série temporal mensal da taxa de atraso |
| `delay_distribution_by_mode(df)` | Distribuição de dias de atraso por modal |
| `heatmap_market_mode(df)` | Matriz mercado vs. modal com taxa de atraso |
| `summary_table_shipping(df)` | Tabela consolidada modal vs. métricas para relatório |

---

### `hypothesis.py`

Testes estatísticos não-paramétricos para validar se as diferenças observadas na EDA são significativas.

| Função | Teste | Uso |
| --- |  --- | --- |
| `mannwhitney_test` | Mann-Whitney U | Comparação de dois grupos |
| `mannwhitney_analysis` | Mann-Whitney U manual | Análise de desconto vs. atraso por segmento |
| `kruskal_test` | Kruskal-Wallis H | Comparação de k grupos |
| `test_dunn` | Dunn post-hoc (FDR/Bonferroni) | Comparações pairwise após Kruskal-Wallis |
| `plot_heatmap_dunn` | - | Heatmap Plotly com estatísticas Z do teste de Dunn |
| `chi-squared` | Qui-quadrado de independência | Associação entre variáveis categóricas |
| `effect_size` | Cliff's Delta | Tamanho de efeito pairwise entre grupos ordinais |
| `spearman_df` | Correlação de Spearman | Correlção por grupo com p-valor |

**Métricas de tamanho de efeito suportadas:** rank-biserial (r), eta² (Kruskal), Cliff's Delta, Cramér's V.

---

### `modeling.py`

Pipeline completo de modelagem preditiva para classificação binária (`late_delivery_risk`).

**Pipeline de treinamento:**

1. **Feature Engineering** - variáveis temporais (`order_month`, `order_dow`, `order_quarter`, `is_weekend_order`), distância haversine entre cliente e centróide do mercado (`geo_distance_km`), target encoding com Leave-One-Out e smoothing bayesiano (`route_delay_rate`), e volume semanal de pedidos (`period_volume`).
2. **Split sem leakage** - holdout temporal de 20%.
3. **Modelo inicial rápido** - seleção de features via SHAP (threshold configurável).
4. **Tuning Optuna** - X trials com `MedianPruner` apenas nas features sobreviventes.
5. **Treino final** - `xgb.Booster` com cross-validation estratificada (n folds).
6. **SHAP** - calculado via `pred_contribs=True` (TreeSHAP nativo, sem `shap.TreeExplainer`).
7. **Persistência híbrida** - modelo em `.ubf`, dados em `.parquet`, metadados em `.json`, bundle completo em `.joblib`.

**Visualização SHAP geradas:**

- `bar` - importância global média por feature
- `beeswarm` - distribuição de impacto (direção e magnitude)
- `waterfall_low` / `waterfall_high` / `waterfall_uncertainty` - perfis de risco individual
- `heatmap` - padrões globais de impacto em amostra

---

### `project_types.py`

Dataclass `ModelResult` que encapsula todo o resultado do treinamento, pronto para consumo no relatório Quarto.

**Campos principais:**

- `model` - `xgb.Booster` treinado
- `auc_cv` / `auc_holdout` - métricas de avaliação
- `shap_values` - `shap.Explanation` com valores TreeSHAP
- `shap_mean_abs` - importância global por feature
- `top_delay_drivers` - top causas com direção (aumenta/reduz risco)
- `risk_profiles` - perfis pré-computados (baixo / incerteza / alto risco)
- `delay_rate_by_feature` - taxa de atraso observada por dimensão cruzada com SHAP médio

---

## Configuração e Execução

### Pré-requisitos

- Python >= 3.14
- [UV](https://docs.astral.sh/uv/) instalado
- [Quarto CLI](https://quarto.org/) instalado
- GPU opcional (o pipeline usa `device: cuda` por padrão; altere para `cpu` em `CFG` se necessário)

---

## Dados

O dataset utilizado é o **DataCo Smart Supply Chain for Big Data Analysis**, disponível publicamente no [Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis/data).

Após o download, coloque o arquivo em:

```
data/DataCoSupplyChainDataset.csv
```

O dataset **não é versionado** neste repositório.

---

### Instalar bibliotecas

```bash
uv sync
```

### Treinamento do modelo

É necessário treinar o modelo antes de tentar gerar o relatório. O modelo será salvo em `model/YYYY_MM_DD_dataco/`.

```bash
uv run python src/modeling.py
```

### Geração do relatório

O relatório HTML será salvo em `docs/report.html`

```bash
quarto render report/report.qmd
```

![relatorio1](readme/relatorio1.png)

![relatorio2](readme/relatorio2.png)

![relatorio3](readme/relatorio3.png)

![relatorio4](readme/relatorio4.png)

![relatorio5](readme/relatorio5.png)

![relatorio6](readme/relatorio6.png)