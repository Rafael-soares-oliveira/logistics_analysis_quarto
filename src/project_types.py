from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import xgboost as xgb
    from polars import DataFrame
    from shap import Explanation


# --- Resultado padronizado ---
@dataclass
class ModelResult:
    model_name: str
    model: xgb.Booster
    auc_cv: float
    auc_holdout: float | None
    shap_values: Explanation
    X_test_df: DataFrame
    feature_cols: list[str]
    best_params: dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------
    # Campos de diagnóstico - "Por que atrasamos?"
    # Calculados uma vez em train_final_model e prontos para uso no relatório Quarto
    # ---------------------------------------------

    # Importância média global: feature -> | SHAP | médio
    # Uso: ranking de causas, bar chart importância
    shap_mean_abs: dict[str, float] = field(default_factory=dict)

    # Contribuição média por classe de cada feature categórica
    # Uso: responder "qual categoria de shipping_mode mais atrasa?"
    shap_by_category: dict[str, dict[str, float]] = field(default_factory=dict)

    # Top N causas globais com label legível e direção (aumenta/reduz risco)
    # Uso: callouts e bullets narrativos no relatório
    top_delay_drivers: list[dict[str, Any]] = field(default_factory=list)

    # Perfis de risco pré-computados (baixo / incerteza / alto)
    # Uso: waterfall + tabela de fatores dominantes por perfil
    risk_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Taxa de atraso observada por grupo, cruzada com SHAP médio do grupo
    # Uso: tabelas de diagnóstico por dimensão (modal, mercado, departamento)
    delay_rate_by_feature: dict[str, DataFrame] = field(default_factory=dict)
