"""Carregamento e pré-processamento do dataset DataCo Smart Supply Chain."""

from pathlib import Path
from typing import cast

import polars as pl

DATA_PATH = Path("../data/DataCoSupplyChainDataset.csv")
COLS_RENAME = {
    "Type": "payment_type",
    "Days for shipping (real)": "days_for_shipping_real",
    "Days for shipment (scheduled)": "days_shipping_scheduled",
    "Benefit per order": "benefit_per_order",
    "Sales per customer": "sales_per_customer",
    "Delivery Status": "delivery_status",
    "Late_delivery_risk": "late_delivery_risk",
    "Category Id": "category_id",
    "Category Name": "category_name",
    "Customer City": "customer_city",
    "Customer Country": "customer_country",
    "Customer Id": "customer_id",
    "Customer Segment": "customer_segment",
    "Customer State": "customer_state",
    "Department Id": "department_id",
    "Department Name": "department_name",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Market": "market",
    "Order City": "order_city",
    "Order Country": "order_country",
    "order date (DateOrders)": "order_date",
    "Order Id": "order_id",
    "Order Item Discount": "item_discount",
    "Order Item Discount Rate": "item_discount_rate",
    "Order Item Id": "item_id",
    "Order Item Product Price": "item_product_price",
    "Order Item Profit Ratio": "item_profit_ratio",
    "Order Item Quantity": "item_quantity",
    "Sales": "sales",
    "Order Item Total": "item_total",
    "Order Profit Per Order": "order_profit",
    "Order Region": "order_region",
    "Order State": "order_state",
    "Order Status": "order_status",
    "Product Card Id": "product_card_id",
    "Product Category Id": "product_category_id",
    "Product Name": "product_name",
    "Product Price": "product_price",
    "Product Status": "product_status",
    "shipping date (DateOrders)": "shipping_date",
    "Shipping Mode": "shipping_mode",
}


def load_dataset(
    path: Path = DATA_PATH, cols_rename: dict[str, str] = COLS_RENAME
) -> tuple[pl.LazyFrame, int, int]:
    """Carrega e pré-processa o dataset principal."""
    # Importar apenas colunas especificadas
    keep_cols = list(cols_rename.keys())

    df = pl.read_csv(path, encoding="iso-8859-1", columns=keep_cols)

    # Converte para Lazy
    df = df.lazy()

    df = df.rename(cols_rename)

    df = (
        df.with_columns(
            (
                pl.col("order_date").str.strptime(
                    pl.Datetime,
                    format="%m/%d/%Y %H:%M",
                )
            ),
            (
                pl.col("shipping_date").str.strptime(
                    pl.Datetime,
                    format="%m/%d/%Y %H:%M",
                )
            ),
        )
        .filter(pl.col("order_id").is_not_null())
        .unique()
        .with_columns(
            pl.col("late_delivery_risk").cast(pl.Boolean),
            (
                pl.col("days_for_shipping_real") - pl.col("days_shipping_scheduled")
            ).alias("shipping_delay_days"),
        )
    )

    n_rows = cast("pl.DataFrame", df.select(pl.len()).collect()).item()
    n_cols = df.collect_schema().len()

    return df, n_rows, n_cols
