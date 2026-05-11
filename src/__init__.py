"""src - módulos de análise para o relatório DataCo Supply Chain."""

from data_loader import load_dataset
from eda import (
    delay_distribution_by_mode,
    executive_metrics,
    heatmap_market_mode,
    late_by_category,
    late_by_department,
    late_by_market,
    late_by_shipping_mode,
    monthly_late_rate,
    summary_table_shipping,
)
from hypothesis import (
    chi_squared,
    effect_size,
    kruskal_test,
    mannwhitney_analysis,
    mannwhitney_test,
    plot_heatmap_dunn,
    spearman_df,
    test_dunn,
)
from modeling import generate_shap_plots, load_model_result

__all__ = [
    # data_loader
    "load_dataset",
    # eda
    "executive_metrics",
    "late_by_shipping_mode",
    "late_by_market",
    "late_by_department",
    "late_by_category",
    "monthly_late_rate",
    "delay_distribution_by_mode",
    "heatmap_market_mode",
    "summary_table_shipping",
    # hypothesis
    "mannwhitney_test",
    "mannwhitney_analysis",
    "kruskal_test",
    "test_dunn",
    "chi_squared",
    "effect_size",
    "spearman_df",
    # modeling
    "load_model_result",
    "generate_shap_plots",
    "plot_heatmap_dunn",
]
