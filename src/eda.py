"""Análise exploratória do dataset DataCo."""

from typing import cast

import polars as pl

# --- Constantes ---
MARKET_PT = {
    "LATAM": "América Latina",
    "Europe": "Europa",
    "Pacific Asia": "Ásia-Pacífico",
    "USCA": "EUA/Canadá",
    "Africa": "África",
}

MODES = ["Standard Class", "First Class", "Second Class", "Same Day"]


def executive_metrics(df: pl.LazyFrame) -> dict:
    """Retorna métricas de alto nível para o resumo executivo."""
    total_orders = cast(
        "pl.DataFrame", df.select(pl.col("order_id").n_unique()).collect()
    ).item()

    late = cast(
        "pl.DataFrame",
        (
            df.filter(pl.col("delivery_status").str.contains("Late"))
            .select(pl.col("order_id").n_unique())
            .collect()
        ),
    ).item()

    late_pct = round(late / total_orders * 100, 2)

    avg_delay = cast(
        "pl.DataFrame",
        (
            df.filter(pl.col("shipping_delay_days") > 0)
            .select(pl.col("shipping_delay_days").mean().round(2))
            .collect()
        ),
    ).item()

    revenue_at_risk = cast(
        "pl.DataFrame",
        (
            df.filter(pl.col("delivery_status").str.contains("Late"))
            .select(pl.col("sales").sum().round(2))
            .collect()
        ),
    ).item()

    total_revenue = cast(
        "pl.DataFrame", (df.select(pl.col("sales").sum().round(2)).collect())
    ).item()

    revenue_at_risk_pct = round(revenue_at_risk / total_revenue * 100, 2)

    worst_mode, late_mode = cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("shipping_mode"))
            .agg(
                (
                    pl.col("delivery_status").str.contains("Late").sum()
                    / pl.len()
                    * 100
                ).alias("late_pct")
            )
            .sort("late_pct", descending=True)
            .head(1)
            .select(["shipping_mode", "late_pct"])
            .collect()
        ),
    ).row()

    worst_market, late_market = cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("market"))
            .agg(
                (
                    pl.col("delivery_status").str.contains("Late").sum()
                    / pl.len()
                    * 100
                ).alias("late_pct")
            )
            .sort("late_pct", descending=True)
            .head(1)
            .select(["market", "late_pct"])
            .collect()
        ),
    ).row()

    date_min = cast(
        "pl.DataFrame", df.select(pl.col("order_date").min().dt.date()).collect()
    ).item()

    date_max = cast(
        "pl.DataFrame", df.select(pl.col("order_date").max().dt.date()).collect()
    ).item()

    return {
        "total_orders": total_orders,
        "late_orders": late,
        "late_pct": late_pct,
        "avg_delay_days": avg_delay,
        "revenue_at_risk": revenue_at_risk,
        "revenue_at_risk_pct": revenue_at_risk_pct,
        "total_revenue": total_revenue,
        "worst_shipping_mode": worst_mode,
        "worst_shipping_mode_pct": round(late_mode, 2),
        "worst_market": worst_market,
        "worst_market_pct": round(late_market, 2),
        "date_min": date_min,
        "date_max": date_max,
    }


def late_by_shipping_mode(df: pl.LazyFrame) -> pl.DataFrame:
    """Atrasos por modo de entrega."""
    return cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("shipping_mode"))
            .agg(
                [
                    pl.len().alias("total"),
                    pl.col("delivery_status").str.contains("Late").sum().alias("late"),
                ]
            )
            .with_columns(
                (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct")
            )
            .sort("late_pct", descending=True)
            .collect()
        ),
    )


def late_by_market(
    df: pl.LazyFrame, rename: dict[str, str] = MARKET_PT
) -> pl.DataFrame:
    """Atrasos por mercado."""
    return cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("market"))
            .agg(
                [
                    pl.len().alias("total"),
                    pl.col("delivery_status").str.contains("Late").sum().alias("late"),
                ]
            )
            .with_columns(
                [
                    (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct"),
                    pl.col("market").replace(rename).alias("market_pt"),
                ]
            )
            .sort("late_pct", descending=True)
            .collect()
        ),
    )


def late_by_department(df: pl.LazyFrame) -> pl.DataFrame:
    """Atrasos por departamento."""
    return cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("department_name"))
            .agg(
                [
                    pl.len().alias("total"),
                    pl.col("delivery_status").str.contains("Late").sum().alias("late"),
                ]
            )
            .with_columns(
                (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct")
            )
            .sort("late_pct", descending=True)
            .collect()
        ),
    )


def late_by_category(df: pl.LazyFrame, top_n: int = 12) -> pl.DataFrame:
    """Atrasos por categoria."""
    return cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("category_name"))
            .agg(
                [
                    pl.len().alias("total"),
                    pl.col("delivery_status").str.contains("Late").sum().alias("late"),
                ]
            )
            .with_columns(
                (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct")
            )
            .sort("late_pct", descending=True)
            .head(top_n)
            .collect()
        ),
    )


def monthly_late_rate(df: pl.LazyFrame) -> pl.DataFrame:
    """Atraso por série temporal mensal."""
    return cast(
        "pl.DataFrame",
        (
            df.with_columns(pl.col("order_date").dt.truncate("1mo").alias("month"))
            .group_by(pl.col("month"))
            .agg(
                [
                    pl.len().alias("total"),
                    pl.col("delivery_status").str.contains("Late").sum().alias("late"),
                ]
            )
            .with_columns(
                (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct")
            )
            .sort(pl.col("month"))
            .collect()
        ),
    )


def delay_distribution_by_mode(df: pl.LazyFrame) -> pl.DataFrame:
    """Dias de atraso por modal para box/violin plots."""
    return cast(
        "pl.DataFrame",
        (
            df.select(["shipping_mode", "shipping_delay_days"])
            .filter(pl.col("shipping_delay_days").is_not_null())
            .collect()
        ),
    )


def heatmap_market_mode(
    df: pl.LazyFrame, rename: dict[str, str] = MARKET_PT, modes: list[str] = MODES
) -> pl.DataFrame:
    """
    Matriz para mapa de calor para os dias de atraso entre mercado e modo de envio.
    """
    return cast(
        "pl.DataFrame",
        (
            df.group_by(["market", "shipping_mode"])
            .agg(
                pl.len().alias("total"),
                pl.col("delivery_status").str.contains("Late").sum().alias("late"),
            )
            .with_columns(
                (pl.col("late") / pl.col("total") * 100).round(2).alias("late_pct"),
                pl.col("market").replace(rename).alias("market_pt"),
            )
            .pivot(
                on="shipping_mode",
                index="market_pt",
                values="late_pct",
                aggregate_function="mean",
                on_columns=modes,
            )
            .collect()
        ),
    )


def summary_table_shipping(df: pl.LazyFrame) -> pl.DataFrame:
    """Tabela consolidada modal vs. métricas para exibição no relatório."""
    return cast(
        "pl.DataFrame",
        (
            df.group_by(pl.col("shipping_mode"))
            .agg(
                [
                    pl.len().alias("Pedidos"),
                    pl.col("delivery_status")
                    .str.contains("Late")
                    .sum()
                    .alias("Atrasados"),
                    (
                        pl.col("delivery_status").str.contains("Late").sum()
                        / pl.len()
                        * 100
                    )
                    .round(1)
                    .alias("Taxa de Atraso (%)"),
                    pl.col("shipping_delay_days")
                    .mean()
                    .round(1)
                    .alias("Atraso Médio (dias)"),
                    pl.col("sales").mean().round(2).alias("Venda Média (USD)"),
                ]
            )
            .sort("Taxa de Atraso (%)", descending=True)
            .rename({"shipping_mode": "Modal de Envio"})
            .collect()
        ),
    )
