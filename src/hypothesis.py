"""
Testes não-paramétricos e tamanho de efeito para análise aprofundada.

Funções:
    mannwhitney_test: Mann-Whitney U (2 grupos)
    kruskal_test: Kruskal-Wallis H (k grupos)
    test_dunn: Post-hoc Dunn com correção de Bonferroni
    chi_squared: Qui-quadrado de independência para variáveis categóricas
    effect_size: Cliff's delta (ordinal) ou r de rank-biserial
"""

from itertools import combinations
from typing import Literal, cast

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

# --- Interpretar valores ---
_CONFIGS = {
    "r": {
        "thresholds": [0.1, 0.3, 0.5],
        "labels": ["Desprezível", "Pequeno", "Médio", "Grande"],
    },
    "eta2": {
        "thresholds": [0.01, 0.06, 0.14],
        "labels": ["Desprezível", "Pequeno", "Médio", "Grande"],
    },
    "cliffs_d": {
        "thresholds": [0.147, 0.33, 0.474],
        "labels": ["Desprezível", "Pequeno", "Médio", "Grande"],
    },
    "cramers_v": {
        "thresholds": [0.1, 0.3, 0.5],
        "labels": ["Desprezível", "Fraco", "Moderado", "Forte"],
    },
}


def _interpret_value(effect_type: str, value: float) -> str:
    """
    Retorna o rótulo apropriado com base nos limiares.

    Args:
        effect_type (str): valor estatístico a ser rotulado.
        value (float): Valor da estatística a ser rotulada.

    Returns:
        Classificação da estatística.
    """
    cfg = _CONFIGS[effect_type]
    thresholds = cast("list[float]", cfg["thresholds"])
    labels = cast("list[str]", cfg["labels"][:-1])

    for threshold, label in zip(thresholds, labels, strict=False):
        if value < threshold:
            return label

    return str(cfg["labels"][-1])


# --- Mann-Whitney U ---
def mannwhitney_test(
    df: pl.LazyFrame,
    value_col: str,
    group_col: str,
    groups: list[str],
    alpha: float = 0.05,
) -> dict:
    """
    Mann-Whitney U entre dois grupos. Retorna dict com: U, p_value, effect_r (rank_biserial), interpretation.
    """
    group_a, group_b = groups

    # Agregar os grupos em listas
    data = (
        df.filter(pl.col(group_col).is_in([group_a, group_b]))
        .select([group_col, value_col])
        .collect()
    )
    data = cast("pl.DataFrame", data)

    # Extração direta para Numpy
    a = data.filter(pl.col(group_col) == group_a).get_column(value_col).to_numpy()
    b = data.filter(pl.col(group_col) == group_b).get_column(value_col).to_numpy()

    if len(a) == 0 or len(b) == 0:
        raise ValueError("Um ou ambos os grupos estão vazios após a filtragem.")

    # Calcular teste
    stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")

    # Effect size: Rank-biserial correlation
    n1, n2 = len(a), len(b)
    r = 1 - (2 * stat) / (n1 * n2)
    abs_r = abs(r)  # Garantir que não será negativo

    return {
        "group_a": group_a,
        "group_b": group_b,
        "U": float(stat),
        "p_value": float(p_value),
        "effect_r": round(float(abs_r), 3),
        "significant": bool(p_value < alpha),
        "interpretation": _interpret_value("r", abs_r),
    }


# --- Kruskal-Wallis ---
def kruskal_test(df: pl.LazyFrame, value_col: str, group_col: str) -> dict:
    """
    Kruskal-Wallis H para k grupos.
    Retorna dict com: H, p_value, eta_squared (efeito global), groups_tested
    """
    agg_data = (
        df.select([group_col, value_col])
        .drop_nulls()
        .group_by(group_col)
        .agg(pl.col(value_col))
        .filter(pl.col(value_col).list.len() > 0)
        .collect()
    )

    agg_data = cast("pl.DataFrame", agg_data)

    groups = agg_data[group_col].to_list()
    samples = agg_data[value_col].to_list()

    stat, p = stats.kruskal(*samples)

    n_total = agg_data[value_col].list.len().sum()
    k = len(samples)
    eta2 = (stat - k + 1) / (n_total - k)

    return {
        "H": float(stat),
        "p_value": float(p),
        "eta_squared": round(float(max(eta2, 0)), 4),
        "significant": bool(p < 0.05),
        "k_groups": k,
        "groups": groups,
        "interpretation": _interpret_value("eta2", eta2),
    }


# --- Dunn post-hoc ---
def test_dunn(
    df: pl.LazyFrame,
    value_col: str,
    group_col: str,
    method: Literal["bonferroni", "fdr"] = "fdr",
    alpha: float = 0.05,
) -> pl.DataFrame:
    """
    Teste de Dunn pairwise com correção de Benjamini-Hochberg (FDR) ou Bonferroni.

    Args:
        df (pl.LazyFrame): Dados de entrada (modo lazy).
        value_col (str): Nome da coluna com os valores numéricos.
        group_col (str): Nome da coluna com os grupos categóricos.
        method (Literal[bonferroni | fdr]): Método usado para testar e ajustar p-valor.

    Returns:
        Tabela com comparações pareadas, incluindo estatísticas z, p-valores brutos e ajustados.
    """
    # Rank global
    df_clean = df.filter(pl.col(value_col).is_not_null())
    df_ranked = df_clean.with_columns(
        pl.col(value_col).rank(method="average").alias("rank")
    )

    # Obter o N total
    total_n = cast("pl.DataFrame", df_clean.select(pl.len()).collect()).item()

    # Estatísticas por grupo
    group_stats = df_ranked.group_by(group_col).agg(
        [pl.len().alias("n"), pl.col("rank").mean().alias("mean_rank")]
    )

    # Combinações pairwise via Cross Join
    pairs = group_stats.join(group_stats, how="cross").filter(
        pl.col(group_col) < pl.col(f"{group_col}_right")
    )

    # Cálculo do Erro Padrão (SE) e Estatísticas Z
    se_expr = ((total_n * (total_n + 1) / 12) ** 0.5) * (
        1 / pl.col("n") + 1 / pl.col("n_right")
    ).sqrt()

    z_expr = (pl.col("mean_rank") - pl.col("mean_rank_right")).abs() / se_expr

    # Materializar DataFrame
    final_df = pairs.with_columns([z_expr.alias("z")]).collect()

    final_df = cast("pl.DataFrame", final_df)

    # P-Value
    z_array = final_df["z"].to_numpy()
    p_raw_array = 2 * (1 - stats.norm.cdf(z_array))

    smt_method = "bonferroni" if method == "bonferroni" else "fdr_bh"
    p_adj_values = multipletests(p_raw_array, method=smt_method)[1]

    return (
        final_df.with_columns(
            [pl.Series("p_raw", p_raw_array), pl.Series("p_adj", p_adj_values)]
        )
        .with_columns([(pl.col("p_adj") < alpha).alias("significant")])
        .select(
            [
                pl.col(group_col).alias("group_a"),
                pl.col(f"{group_col}_right").alias("group_b"),
                pl.col("mean_rank").round(2).alias("mean_rank_a"),
                pl.col("mean_rank_right").round(2).alias("mean_rank_b"),
                pl.col("z").round(3),
                "p_raw",
                "p_adj",
                "significant",
            ]
        )
        .sort("z")
    )


def plot_heatmap_dunn(
    df_dunn: pl.DataFrame, xaxis_title: str, yaxis_title: str
) -> go.Figure:
    # 1. Espelhar os dados para garantir que a matriz seja completa (A vs B e B vs A)
    dunn_mirrored = pl.concat(
        [
            df_dunn,
            df_dunn.select(
                [
                    pl.col("group_b").alias("group_a"),
                    pl.col("group_a").alias("group_b"),
                    pl.all().exclude(["group_a", "group_b"]),
                ]
            ),
        ]
    )

    # 2. Criar pivôs em Polars (Valores e Labels formatados)
    # Formatamos os números no Polars antes do pivot para ganhar performance
    pivot_z = dunn_mirrored.pivot(index="group_a", on="group_b", values="z").sort(
        "group_a"
    )

    pivot_text = (
        dunn_mirrored.with_columns(pl.col("z").cast(pl.String).alias("p_label"))
        .pivot(index="group_a", on="group_b", values="p_label")
        .sort("group_a")
    )

    # 3. Extrair metadados para o Plotly
    # O índice (y) é a primeira coluna, o resto são as colunas (x)
    y_labels = pivot_z["group_a"].to_list()
    x_labels = y_labels
    z_values = pivot_z.select(x_labels).to_numpy().astype(float)
    text_values = pivot_text.select(x_labels).to_numpy()
    mask = np.triu(np.ones_like(z_values, dtype=bool), k=1)
    z_values = np.where(mask, np.nan, z_values)
    text_values = np.where(mask, "", text_values)

    # 4. Plotly Heatmap
    fig = go.Figure(
        go.Heatmap(
            z=z_values,
            x=x_labels,
            y=y_labels,
            text=text_values,
            texttemplate="%{text}",
            colorscale="RdBu_r",
            showscale=False,
            xgap=1,
            ygap=1,
            connectgaps=False,
        )
    )

    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        height=350,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="IBM Plex Sans", size=12),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(t=40, b=60, l=120, r=20),
    )
    return fig


# --- Chi-Squared ---
def chi_squared(df: pl.LazyFrame, col_a: str, col_b: str, alpha: float = 0.05) -> dict:
    """Teste Qui-Quadrado de independência entre duas variáveis categóricas."""
    b_values = (
        cast("pl.DataFrame", df.select(pl.col(col_b).drop_nulls().unique()).collect())
        .get_column(col_b)
        .to_list()
    )

    if not b_values:
        raise ValueError(f"A coluna '{col_b}' não possui valores válidos.")

    # Agrupamento e Pivot
    pivot_df = (
        df.filter(pl.col(col_a).is_not_null() & pl.col(col_b).is_not_null())
        .group_by([col_a, col_b])
        .agg(pl.len().alias("n"))
        .pivot(index=col_a, on=col_b, on_columns=b_values, values="n")
        .fill_null(0)
    )

    matrix = cast(
        "pl.DataFrame", pivot_df.select(pl.exclude(col_a)).collect()
    ).to_numpy()

    if matrix.size == 0 or min(matrix.shape) < 2:
        raise ValueError(
            "Dados insuficientes para calcular o Qui-Quadrado (matriz < 2x2)."
        )

    # Cálculos estatísticos
    chi2, p_value, dof, expected = stats.chi2_contingency(matrix)
    n_total = matrix.sum()

    # Cramér's V
    cramers_v = (
        np.sqrt(chi2 / (n_total * (min(matrix.shape) - 1))) if n_total > 0 else 0.0
    )

    return {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": round(float(cramers_v), 3),
        "significant": bool(p_value < alpha),
        "interpretation": _interpret_value("cramers_v", cramers_v),
    }


# --- Effect Size ---
def effect_size(
    df: pl.LazyFrame,
    value_col: str,
    group_col: str,
) -> pl.DataFrame:
    """Calcula Cliff's delta pairwise entre todos os grupos. Retorna DataFrame com interpretação de magnitude."""
    grouped = (
        df.filter(pl.col(value_col).is_not_null() & pl.col(group_col).is_not_null())
        .group_by(group_col)
        .agg(pl.col(value_col))
        .collect()
    )
    grouped = cast("pl.DataFrame", grouped)

    arrays = {
        g: np.array(v)
        for g, v in zip(
            grouped[group_col].to_list(), grouped[value_col].to_list(), strict=False
        )
    }
    groups = sorted(arrays.keys())

    rows = []
    for g_a, g_b in combinations(groups, 2):
        a, b = arrays[g_a], arrays[g_b]
        n_a, n_b = len(a), len(b)

        if n_a == 0 or n_b == 0:
            continue

        ranks = stats.rankdata(np.concatenate((a, b)))
        u_stat = np.sum(ranks[:n_a]) - (n_a * (n_a + 1)) / 2

        delta = (2 * u_stat) / (n_a * n_b) - 1

        rows.append(
            {
                "group_a": g_a,
                "group_b": g_b,
                "cliffs_delta": round(float(delta), 3),
                "magnitude": _interpret_value("cliffs_d", abs(delta)),
            }
        )

    return pl.DataFrame(rows)


def spearman_df(
    df: pl.LazyFrame, col_a: str, col_b: str, group_col: str
) -> pl.DataFrame:
    result = (
        df.filter(pl.col(col_a).is_not_null() & pl.col(col_b).is_not_null())
        .group_by(group_col)
        .agg(
            [
                pl.corr(pl.col(col_a), pl.col(col_b), method="spearman").alias(
                    "spearman_rho"
                ),
                pl.len().alias("n"),
            ]
        )
        .collect()
    )
    result = cast("pl.DataFrame", result)

    rho = result["spearman_rho"]
    n = result["n"]

    # Cálculo do t-score
    t_sq = (n - 2) / (1 - rho.pow(2).clip(0, 0.9999999999))  # Garantir que não div 0
    t_stat = rho * np.sqrt(t_sq.fill_nan(0))
    p_values = 2 * stats.t.sf(np.abs(t_stat), df=n - 2)

    return (
        result.with_columns([pl.Series("p_value", p_values).round(4)])
        .with_columns(
            [
                (pl.col("p_value") < 0.05).alias("significant"),
                pl.col("spearman_rho").round(4),
            ]
        )
        .sort("spearman_rho")
        .select([group_col, "spearman_rho", "p_value", "n", "significant"])
    )


def mannwhitney_analysis(
    df: pl.LazyFrame, col_a: str, col_b: str, group_col: str
) -> pl.DataFrame:
    """Teste de Mann-Whitney sem utilizar biblioteca scipy."""
    # Ranking global
    df_ranked = df.with_columns(
        [
            (pl.col(col_b) > 0).alias("is_discounted"),
            pl.col(col_a).rank(method="average").alias("rank"),
        ]
    )

    # Agregação por segmento e condição de desconto
    agg_df = df_ranked.group_by([group_col, "is_discounted"]).agg(
        [pl.len().alias("n"), pl.col("rank").sum().alias("rank_sum")]
    )

    # Pivot
    pivoted = agg_df.pivot(
        on="is_discounted",
        on_columns=[True, False],
        index=group_col,
        values=["n", "rank_sum"],
        aggregate_function=None,
        maintain_order=False,
        separator="_",
    ).drop_nulls()

    # Estatísticas de Mann-Whitney U
    result = (
        (
            pivoted.with_columns(
                [
                    (pl.col("n_true") * pl.col("n_false")).alias("n1n2"),
                    (
                        pl.col("rank_sum_true")
                        - (pl.col("n_true") * (pl.col("n_true") + 1) / 2)
                    ).alias("U"),
                ]
            )
            .with_columns(
                [
                    (pl.col("n1n2") / 2).alias("mu_u"),
                    ((pl.col("n1n2") * (pl.col("n_true") + pl.col("n_false") + 1)) / 12)
                    .sqrt()
                    .alias("sigma_u"),
                ]
            )
            .with_columns(
                [pl.min_horizontal("U", pl.col("n1n2") - pl.col("U")).alias("U_min")]
            )
        )
        .with_columns(
            [
                (1 - (2 * pl.col("U_min") / pl.col("n1n2"))).round(3).alias("effect_r"),
                ((pl.col("U") - pl.col("mu_u")).abs() / pl.col("sigma_u")).alias(
                    "z_score"
                ),
            ]
        )
        .with_columns(
            [
                pl.col("z_score")
                .map_batches(
                    lambda s: pl.Series("p_value", 2 * (1 - norm.cdf(s.to_numpy())))
                )
                .alias("p_value")
            ]
        )
        .with_columns(significant=pl.col("p_value") < 0.05)
        .select(
            [
                group_col,
                pl.col("n_false").alias("n_sem_desc"),
                pl.col("n_true").alias("n_com_desc"),
                "U",
                "p_value",
                "effect_r",
                "significant",
            ]
        )
    )

    return cast("pl.DataFrame", result.collect())
