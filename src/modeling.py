"""
Modelagem preditiva: XGBoost com seleção automática de features.

Pipeline:
    1. Preparação dos dados (feature engineering + split sem leakage)
    2. Modelo inicial rápido -> feature importance -> descarte de features fracas
    3. Tuning Optuna apenas com as features sobreviventes (MedianPruner)
    4. Treino final + avaliação no holdout
    5. Persistência do ModelResult em .pkl
    6. Criação dos gráficos SHAP

Nota sobre SHAP:
    Os valores SHAP são calculados via xgb.Booster.predict(pred_contribs=True),
    que utiliza o algoritmo TreeSHAP nativamente sem depender do pacote `shap`
    para o cálculo. Isso evita incompatibilidades com DMatrix categórico e é
    mais eficiente que o shap.TreeExplainer. O pacote `shap` é mantido apenas
    para os plots (shap.Explanation, shap.plots.*).
"""

import copy
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import polars as pl
import scipy.special
import shap
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from data_loader import load_dataset
from project_types import ModelResult

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
log = logging.getLogger(__name__)

rng = np.random.default_rng(seed=42)
today = datetime.today().strftime("%Y_%m_%d")

# -------------------------------------------------------------------------------------
# CONSTANTES
# -------------------------------------------------------------------------------------
DATA_PATH = Path("./data/DataCoSupplyChainDataset.csv")

CAT_COLS = [
    "shipping_mode",
    "market",
    "department_name",
    "customer_segment",
    "payment_type",
    "order_region",
    "category_name",
    "order_country",
]

FEATURE_LABELS = {
    "shipping_mode": "Modalidade de Envio",
    "market": "Mercado",
    "order_region": "Região do Pedido",
    "order_country": "País do Pedido",
    "payment_type": "Tipo de Pagamento",
    "department_name": "Departamento",
    "category_name": "Categoria do Produto",
    "customer_segment": "Segmento do Cliente",
    "geo_distance_km": "Distância Geográfica (km)",
    "order_month": "Mês do Pedido",
    "order_dow": "Dia da Semana",
    "order_quarter": "Trimestre",
    "is_weekend_order": "Pedido no Final de Semana",
    "period_volume": "Volume do Período",
}

CFG = {
    "n_splits": 3,
    "random_state": 42,
    "n_trials": 50,
    "timeout": None,
    "target": "target",
    "device": "cuda",
    "holdout_size": 0.2,
    "num_boost_round": 400,
    "early_stopping_rounds": 20,
    "output_dir": Path.cwd() / "model",
    "model_name": f"{today}_dataco",
    "shap_threshold": 0.01,  # fração mínima do SHAP máximo para manter feature
    "shap_smoothing": 500,  # smoothing bayesiano do target encoding
    "max_bin": 256,
}

# --- Hiperparâmetros fixos para modelo inicial (sem tuning) ---
INITIAL_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

# -------------------------------------------------------------------------------------
# Feature Engineering
# -------------------------------------------------------------------------------------

MARKET_COORDS = {
    "Europe": (50.0, 10.0),
    "LATAM": (-15.0, -60.0),
    "Pacific Asia": (15.0, 105.0),
    "USCA": (40.0, -100.0),
    "Africa": (5.0, 20.0),
}


def _haversine_km(
    lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr
) -> pl.Expr:
    """Distância haversine em km entre dois pontos (graus decimais)."""
    r = 6371.0

    l1r, lo1r = lat1.radians(), lon1.radians()
    l2r, lo2r = lat2.radians(), lon2.radians()

    dlat = l2r - l1r
    dlon = lo2r - lo1r

    a = (dlat / 2).sin() ** 2 + l1r.cos() * l2r.cos() * (dlon / 2).sin() ** 2

    return r * 2 * a.sqrt().arcsin()


def _base_features(df: pl.LazyFrame) -> pl.LazyFrame:
    market_lat = (
        pl.col("market")
        .replace_strict({k: v[0] for k, v in MARKET_COORDS.items()}, default=0.0)
        .cast(pl.Float64)
    )

    market_lon = (
        pl.col("market")
        .replace_strict({k: v[1] for k, v in MARKET_COORDS.items()}, default=0.0)
        .cast(pl.Float64)
    )

    return df.with_columns(
        pl.col("delivery_status").str.contains("Late").cast(pl.Int8).alias("target"),
        pl.col("order_date").dt.month().alias("order_month"),
        pl.col("order_date").dt.weekday().alias("order_dow"),
        pl.col("order_date").dt.quarter().alias("order_quarter"),
        pl.col("order_date").dt.week().alias("_order_week"),
        pl.col("order_date").dt.year().alias("_order_year"),
        pl.col("order_date")
        .dt.weekday()
        .is_in([6, 7])
        .cast(pl.Int8)
        .alias("is_weekend_order"),
        _haversine_km(pl.col("latitude"), pl.col("longitude"), market_lat, market_lon)
        .round(2)
        .alias("geo_distance_km"),
    )


def _historical_encoding_train(
    df: pl.LazyFrame,
    group_cols: list[str],
    global_mean: float,
    smoothing: int,
) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """Calcula estatísticas no treino com Leave-One-Out e retorna o mapping."""
    stats = cast(
        "pl.DataFrame",
        df.group_by(group_cols).agg(_sum=pl.col("target").sum(), _n=pl.len()).collect(),
    )

    # Aplica no treino usando Leave-One-Out para evitar overfitting
    df = (
        df.with_columns(
            _n=pl.len().over(group_cols), _sum=pl.col("target").sum().over(group_cols)
        )
        .with_columns(
            route_delay_rate=(
                (pl.col("_sum") - pl.col("target") + smoothing * global_mean)
                / (pl.col("_n") - 1 + smoothing)
            )
            .mul(100)
            .round(2)
        )
        .drop(["_n", "_sum"])
    )

    return df, stats


def _historical_encoding_test(
    df: pl.LazyFrame,
    stats: pl.DataFrame,
    group_cols: list[str],
    global_mean: float,
    smoothing: int,
) -> pl.LazyFrame:
    """Aplica o mapping do treino no teste (sem Leave-One-Out)."""
    return (
        df.join(stats.lazy(), on=group_cols, how="left")
        .with_columns(
            route_delay_rate=(
                (pl.col("_sum").fill_null(0) + smoothing * global_mean)
                / (pl.col("_n").fill_null(0) + smoothing)
            )
            .mul(100)
            .round(2)
        )
        .drop(["_n", "_sum"])
    )


def _period_volume_train(df: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """
    Calcula period_volume no treino e retorna o mapping de período -> volume.
    Evita leakage no teste calculando os volumes apenas com dados de treino.
    """
    df = df.with_columns(period_volume=pl.len().over(["_order_year", "_order_week"]))

    median_val = cast(
        "pl.DataFrame", df.select(pl.col("period_volume").median()).collect()
    ).item()

    df = df.with_columns(pl.col("period_volume").fill_null(median_val))

    # Mapping para aplicar no teste
    period_stats = cast(
        "pl.DataFrame",
        df.group_by(["_order_year", "_order_week"])
        .agg(pl.col("period_volume").first())
        .collect(),
    )

    return df, period_stats


def _period_volume_test(
    df: pl.LazyFrame, period_stats: pl.DataFrame, global_median: float
) -> pl.LazyFrame:
    """Aplica o mapping de volume do treino no teste (sem recalcular com dados do teste). Períodos não vistos no treino recebem a mediana global do treino."""
    return df.join(
        period_stats.lazy(), on=["_order_year", "_order_week"], how="left"
    ).with_columns(pl.col("period_volume").fill_null(global_median))


def _split_raw(
    df: pl.LazyFrame, test_size: float, seed: int
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split estratificado por 'target'."""
    df = df.with_columns(
        _rel_pos=(
            pl.col("target").shuffle(seed=seed).cum_count().over("target")
            / pl.len().over("target")
        )
    )

    df_train = df.filter(pl.col("_rel_pos") > test_size).drop("_rel_pos")
    df_test = df.filter(pl.col("_rel_pos") <= test_size).drop("_rel_pos")

    return df_train, df_test


def _apply_categorical_encoding(
    df_train: pl.LazyFrame, df_test: pl.LazyFrame, cat_cols: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Garante que o mapeamento de categorias (Categorical) seja idêntico entre treino e teste.

    Categorias presentes no teste mas ausentes no treino são substituídas por null
    para evitar erros do XGBoost ao encontrar categorias desconhecidas.
    """
    with pl.StringCache():
        for col in cat_cols:
            df_train = df_train.with_columns(pl.col(col).cast(pl.Categorical))
            df_test = df_test.with_columns(pl.col(col).cast(pl.Categorical))

        df_train_collected, df_test_collected = cast(
            "list[pl.DataFrame]", pl.collect_all([df_train, df_test])
        )

    # Alinhar o vocabulário do teste ao do treino: categorias desconhecidas -> null
    for col in cat_cols:
        if col not in df_train_collected.columns:
            continue
        train_categories = set(
            df_train_collected[col].cast(pl.String).drop_nulls().to_list()
        )
        unknown_mask = (
            df_test_collected[col].cast(pl.String).is_in(list(train_categories)).not_()
        )
        n_unknown = int(unknown_mask.sum())
        if n_unknown > 0:
            log.warning(
                f"Coluna '{col}': {n_unknown} valor(es) do teste não vistos no treino "
                f"foram substituídos por null."
            )
            df_test_collected = df_test_collected.with_columns(
                pl.when(unknown_mask)
                .then(None)
                .otherwise(pl.col(col))
                .cast(pl.Categorical)
                .alias(col)
            )

    return df_train_collected, df_test_collected


def prepare_data(
    df: pl.LazyFrame, features: dict, cfg: dict
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    log.info("Iniciando preparação dos dados...")

    # 1. Features Independentes (Row-Level)
    df = _base_features(df)

    # 2. Split
    df_train, df_test = _split_raw(df, cfg["holdout_size"], cfg["random_state"])

    # 3. Estatísticas Globais
    global_mean = cast(
        "pl.DataFrame", df_train.select(pl.col("target").mean()).collect()
    ).item()

    # 4. Target Encoding
    group_keys = ["market", "shipping_mode"]
    df_train, route_stats = _historical_encoding_train(
        df_train, group_keys, global_mean, cfg["shap_smoothing"]
    )
    df_test = _historical_encoding_test(
        df_test, route_stats, group_keys, global_mean, cfg["shap_smoothing"]
    )

    # 5. Volume do Período
    df_train, period_stats = _period_volume_train(df_train)
    global_median_volume = cast(
        "pl.DataFrame", df_train.select(pl.col("period_volume").median()).collect()
    ).item()
    df_test = _period_volume_test(df_test, period_stats, global_median_volume)

    # 6. Categorical Encoding (Enum)
    df_train, df_test = _apply_categorical_encoding(df_train, df_test, CAT_COLS)

    # 7. Seleção de Colunas Finais
    feature_cols = list(features.keys())

    final_cols = ["target"] + feature_cols

    # 8. Coleta Final
    log.info("Selecionando colunas finais...")
    df_train_final = df_train.select(final_cols)
    df_test_final = df_test.select(final_cols)

    log.info(
        f"Pipeline finalizado. Treino: {df_train_final.shape}, "
        f"Features: {len(feature_cols)}"
    )

    return df_train_final, df_test_final, feature_cols


def _prepare_cv_folds(df: pl.DataFrame, n_splits: int, seed: int) -> pl.DataFrame:
    """Utiliza a estratégia de coluna de fold para evitar cópias de memória."""
    return df.with_columns(
        fold=(
            pl.col("target").shuffle(seed=seed).cum_count().over("target") % n_splits
        ).cast(pl.Int8)
    )


# -------------------------------------------------------------------------------------
# Modelo Inicial para Feature Importance
# -------------------------------------------------------------------------------------
def extract_best_features(
    df_train: pl.DataFrame,
    feature_cols: list[str],
    initial_params: dict = INITIAL_PARAMS,
    cfg: dict[str, Any] = CFG,
) -> list[str]:
    """Treinamento inicial para extrair feature importance antes do treino final."""
    log.info("Treinando modelo inicial (CV) para feature importance...")

    n_splits = 3

    # Hiperparâmetros iniciais
    params = {
        **initial_params,
        "device": cfg.get("device", "cpu"),
        "seed": cfg["random_state"],
    }

    df_cv = _prepare_cv_folds(df_train, n_splits, cfg["random_state"])

    total_importance = {feat: 0.0 for feat in feature_cols}

    for fold_idx in range(n_splits):
        train_df = df_cv.filter(pl.col("fold") != fold_idx)
        val_df = df_cv.filter(pl.col("fold") == fold_idx)

        y_train = train_df["target"]
        y_val = val_df["target"]

        # Calcular scale_pos_weight baseado no treino atual
        n_pos = int(y_train.sum())
        n_neg = len(y_train) - n_pos
        spw = round(n_neg / n_pos, 2) if n_pos > 0 else 1.0

        params_with_spw = {**params, "scale_pos_weight": spw}

        dtrain = xgb.QuantileDMatrix(
            train_df.select(feature_cols), label=y_train, enable_categorical=True
        )
        dval = xgb.QuantileDMatrix(
            val_df.select(feature_cols),
            label=y_val,
            enable_categorical=True,
            ref=dtrain,
        )

        # 2. Treina o modelo para o fold
        model = xgb.train(
            params_with_spw,
            dtrain,
            num_boost_round=cfg["num_boost_round"],
            evals=[(dval, "eval")],
            early_stopping_rounds=cfg["early_stopping_rounds"],
            verbose_eval=False,
        )

        # Acumula a importância (Gain)
        scores = model.get_score(importance_type="gain")

        for feat, score in scores.items():
            total_importance[feat] += round(cast("float", score) / n_splits, 2)

    max_gain = max(total_importance.values()) if total_importance else 1.0
    relative_threshold = max_gain * cfg["shap_threshold"]

    selected_feats = [
        f for f, gain in total_importance.items() if gain >= relative_threshold
    ]

    log.info(
        f"Threshold de gain: {relative_threshold:.4f} ({cfg['shap_threshold'] * 100:.1f}% do máximo={max_gain:.2f}). "
        f"Selecionadas {len(selected_feats)} de {len(feature_cols)} features."
    )

    return selected_feats


# -------------------------------------------------------------------------------------
# Otimização Optuna
# -------------------------------------------------------------------------------------
def train_optuna_study(
    df_train: pl.DataFrame, best_features: list[str], cfg: dict[str, Any]
) -> optuna.Study:
    """Retorna função objective para Optuna usando QuantileDMatrix e xgb.Booster."""
    log.info(f"Otimizando hiperparâmetros para {len(best_features)} features...")
    df_cv = _prepare_cv_folds(df_train, cfg["n_splits"], cfg["random_state"])

    cv_data = []
    for fold_idx in range(cfg["n_splits"]):
        t_df = df_cv.filter(pl.col("fold") != fold_idx)
        v_df = df_cv.filter(pl.col("fold") == fold_idx)

        y_t, y_v = t_df["target"], v_df["target"]

        # Cálculo do Scale Pos Weight
        spw = round((len(t_df) - int(y_t.sum())) / y_t.sum(), 2)

        dtrain = xgb.QuantileDMatrix(
            t_df.select(best_features), label=y_t, enable_categorical=True
        )
        dval = xgb.QuantileDMatrix(
            v_df.select(best_features), label=y_v, enable_categorical=True, ref=dtrain
        )

        cv_data.append((dtrain, dval, spw))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": cfg.get("device", "cuda"),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
            "lambda": trial.suggest_float("lambda", 1e-8, 10.0, log=True),
            "alpha": trial.suggest_float("alpha", 1e-8, 10.0, log=True),
            "grow_policy": trial.suggest_categorical(
                "grow_policy", ["depthwise", "lossguide"]
            ),
        }

        if params["grow_policy"] == "lossguide":
            params["max_leaves"] = trial.suggest_int("max_leaves", 16, 128)

        fold_scores = []

        for i, (dtrain, dval, spw) in enumerate(cv_data):
            model = xgb.train(
                {**params, "scale_pos_weight": spw},
                dtrain,
                num_boost_round=cfg["num_boost_round"],
                evals=[(dval, "eval")],
                early_stopping_rounds=cfg["early_stopping_rounds"],
                verbose_eval=False,
            )

            score = model.best_score
            fold_scores.append(score)

            trial.report(score, step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=1)
    )

    study.optimize(
        objective,
        n_trials=cfg["n_trials"],
        timeout=cfg["timeout"],
        show_progress_bar=True,
    )

    log.info(f"Otimização concluída. Melhor AUC (CV) = {study.best_value:.4f}")

    return study


# -------------------------------------------------------------------------------------
# Diagnóstico: "Por que atrasamos?"
# -------------------------------------------------------------------------------------
def _compute_diagnostics(
    shap_values: shap.Explanation,
    X_test: pl.DataFrame,
    y_test: pl.Series,
    feature_labels: dict[str, str],
    top_n: int = 8,
) -> dict:
    """
    Calcula todos os campos de diagnóstico a partir dos SHAP values já computados.

    Retorna um dict com as chaves que alimentam os campos extras do ModelResult:
        - shap_mean_abs
        - shap_by_category
        - top_delay_drivers
        - risk_profiles
        - delay_rate_by_feature

    Separado do treino para facilitar testes unitários e reprocessamento.
    """

    shap_array: np.ndarray = shap_values.values  # (n, n_features)
    feature_names: list[str] = shap_values.feature_names  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # 1. Importância global: |SHAP| médio por feature
    # ------------------------------------------------------------------
    mean_abs = {
        f: float(np.abs(shap_array[:, i]).mean()) for i, f in enumerate(feature_names)
    }
    shap_mean_abs = dict(sorted(mean_abs.items(), key=lambda x: x[1], reverse=True))

    # ------------------------------------------------------------------
    # 2. Top-N causas com direção predominante
    # ------------------------------------------------------------------
    top_delay_drivers: list[dict] = []
    for feat in list(shap_mean_abs.keys())[:top_n]:
        col_idx = feature_names.index(feat)
        mean_shap = float(shap_array[:, col_idx].mean())
        top_delay_drivers.append(
            {
                "feature": feat,
                "label": feature_labels.get(feat, feat),
                "mean_shap": round(mean_shap, 4),
                "mean_abs_shap": round(shap_mean_abs[feat], 4),
                # direção positiva = aumenta risco de atraso
                "direction": "aumenta risco" if mean_shap > 0 else "reduz risco",
            }
        )

    # ------------------------------------------------------------------
    # 3. SHAP médio por categoria (features categóricas)
    # ------------------------------------------------------------------
    cat_features = [f for f in feature_names if f in CAT_COLS]
    shap_by_category: dict[str, dict[str, float]] = {}

    for feat in cat_features:
        if feat not in X_test.columns:
            continue
        col_idx = feature_names.index(feat)
        feat_shap = shap_array[:, col_idx]
        feat_vals = X_test[feat].cast(pl.String).to_numpy()

        categories = [v for v in np.unique(feat_vals) if v is not None]
        shap_by_category[feat] = {
            cat: round(float(feat_shap[feat_vals == cat].mean()), 4)
            for cat in categories
        }

    # ------------------------------------------------------------------
    # 4. Taxa de atraso observada + SHAP médio por grupo (dimensões-chave)
    # ------------------------------------------------------------------
    diagnostic_features = [
        f for f in CAT_COLS if f in feature_names and f in X_test.columns
    ]
    delay_rate_by_feature: dict[str, pl.DataFrame] = {}

    y_arr = y_test.to_numpy()
    for feat in diagnostic_features:
        col_idx = feature_names.index(feat)
        feat_shap = shap_array[:, col_idx]
        feat_vals = X_test[feat].cast(pl.String).to_numpy()

        records = []
        for cat in np.unique(feat_vals[feat_vals != None]):  # noqa: E711
            mask = feat_vals == cat
            records.append(
                {
                    "categoria": cat,
                    "n_pedidos": int(mask.sum()),
                    "late_rate": round(float(y_arr[mask].mean() * 100), 2),
                    "mean_shap": round(float(feat_shap[mask].mean()), 4),
                }
            )

        delay_rate_by_feature[feat] = pl.DataFrame(records).sort(
            "mean_shap", descending=True
        )

    return {
        "shap_mean_abs": shap_mean_abs,
        "shap_by_category": shap_by_category,
        "top_delay_drivers": top_delay_drivers,
        "delay_rate_by_feature": delay_rate_by_feature,
    }


# -------------------------------------------------------------------------------------
# Treino Final + Avaliação Holdout
# -------------------------------------------------------------------------------------
def train_final_model(
    df_train: pl.DataFrame,
    df_test: pl.DataFrame,
    best_features: list[str],
    study: optuna.Study,
    cfg: dict[str, Any],
) -> ModelResult:
    """
    Treina o modelo final com todos os dados de treino usando os melhores
    hiperparâmetros do Optuna. Avalia no holdout e computa SHAP values.

    Observações:
        - Usa DMatrix padrão (não QuantileDMatrix) pois pred_contribs=True
          requer acesso à estrutura interna das árvores, disponível apenas
          no DMatrix convencional.
        - SHAP values calculados via model.predict(pred_contribs=True):
          algoritmo TreeSHAP nativo do XGBoost, sem dependência do
          shap.TreeExplainer — mais rápido e sem problemas de aditividade
          com features categóricas.
    """
    log.info("Iniciando treino final com melhores hiperparâmetros...")

    best_params = {
        **study.best_params,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": cfg.get("device", "cpu"),
        "seed": cfg["random_state"],
    }

    X_train = df_train.select(best_features)
    X_test = df_test.select(best_features)
    y_train = df_train["target"]
    y_test = df_test["target"]

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    best_params["scale_pos_weight"] = round(n_neg / n_pos, 2)

    dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
    dtest = xgb.DMatrix(X_test, label=y_test, enable_categorical=True)

    model = xgb.train(
        best_params,
        dtrain,
        num_boost_round=cfg["num_boost_round"],
        evals=[(dtrain, "train"), (dtest, "holdout")],
        early_stopping_rounds=cfg["early_stopping_rounds"],
        verbose_eval=50,
    )

    # Avaliação no holdout
    y_pred_proba = model.predict(dtest, iteration_range=(0, model.best_iteration + 1))
    auc_holdout = float(roc_auc_score(y_test.to_numpy(), y_pred_proba))
    log.info(f"AUC Holdout: {auc_holdout:.4f}")

    # SHAP values via XGBoost nativo (pred_contribs=True)
    # Mais eficiente que shap.TreeExplainer e totalmente compatível com
    # DMatrix categórico — sem risco de erro de aditividade.
    # Retorna shape (n_samples, n_features + 1): última coluna é o bias (expected value).
    log.info("Calculando SHAP values via pred_contribs...")
    raw_contribs = model.predict(
        dtest,
        pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1),
    )
    shap_array = raw_contribs[:, :-1]  # contribuições por feature
    expected_value = float(raw_contribs[0, -1])  # bias (constante para o modelo)

    shap_values = shap.Explanation(
        values=shap_array,
        base_values=np.full(len(shap_array), expected_value),
        data=X_test.to_numpy(),
        feature_names=best_features,
    )
    log.info(f"SHAP values calculados. Expected value (bias): {expected_value:.4f}")

    # Diagnóstico: campos para o relatório ("Por que atrasamos?")
    log.info("Computando campos de diagnóstico...")
    diagnostics = _compute_diagnostics(
        shap_values=shap_values,
        X_test=X_test,
        y_test=y_test,
        feature_labels=FEATURE_LABELS,
    )

    # Persistência
    output_dir: Path = cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    result = ModelResult(
        model_name=cfg["model_name"],
        model=model,
        auc_cv=study.best_value,
        auc_holdout=auc_holdout,
        shap_values=shap_values,
        X_test_df=df_test.select(best_features),
        feature_cols=best_features,
        best_params=best_params,
        **diagnostics,
    )

    log.info("Modelo final treinado.")

    return result


def save_model_result(result: ModelResult, cfg: dict):
    """
    Salva o ModelResult de forma híbrida para máxima compatibilidade e segurança. Cria uma subpasta com o nome do modelo dentro do output_dir.
    """
    # 1. Preparar diretórios
    base_dir: Path = Path(cfg["output_dir"]) / cfg["model_name"]
    base_dir.mkdir(parents=True, exist_ok=True)

    # 2. Salvar o modelo XGBoost no formato nativo
    model_path = base_dir / "model.ubf"
    result.model.save_model(model_path)

    # 3. Salvar o DataFrame de teste em Parquet
    test_data_path = base_dir / "X_test.parquet"
    result.X_test_df.write_parquet(test_data_path)

    # 4. Salvar hiperparâmetros e métricas em JSON
    metadata = {
        "model_name": result.model_name,
        "auc_cv": result.auc_cv,
        "auc_holdout": result.auc_holdout,
        "feature_cols": result.feature_cols,
        "best_params": result.best_params,
    }

    with open(base_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # 5. Salvar o objeto completo (DataClass) via Joblib/Pickle
    full_obj_path = base_dir / "result_bundle.joblib"
    joblib.dump(result, full_obj_path)

    log.info(f"ModelResult salvo em : {base_dir}")


# -------------------------------------------------------------------------------------
# Visualização SHAP
# -------------------------------------------------------------------------------------
def _rename_shap_features(
    shap_exp: shap.Explanation, original_feature_names: list[str]
) -> shap.Explanation:
    """Substitui nomes técnicos por labels legíveis nos SHAP values."""
    exp = copy.copy(shap_exp)
    current_names = (
        shap_exp.feature_names
        if shap_exp.feature_names is not None
        else original_feature_names
    )
    exp.feature_names = [FEATURE_LABELS.get(f, f) for f in current_names]
    return exp


def load_model_result(model_dir: str) -> ModelResult:
    """
    Carrega o ModelResult salvo.
    """
    result_path = Path(model_dir) / "result_bundle.joblib"

    if not result_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {result_path}")

    log.info(f"Carregando ModelResult de: {result_path}")
    return joblib.load(result_path)


def _shap_rcparams():
    """Aplica rcParams consistentes para todos os plots SHAP."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )


def _plot_shap_bar(shap_exp: shap.Explanation) -> plt.Figure:
    """
    Bar plot de importância global média.
    Pergunta respondida: "Quais fatores mais contribuem para atrasos?"
    """
    fig = plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values=shap_exp, show=False)
    plt.title(
        "Fatores que mais contribuem para atrasos na entrega",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    plt.xlabel("Impacto médio (|valor SHAP|)", fontsize=11)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _plot_shap_beeswarm(shap_exp: shap.Explanation) -> plt.Figure:
    """
    Beeswarm plot de distribuição de impacto por feature.
    Pergunta respondida: "Como cada fator age, valor alto vs. baixo?"
    """
    fig = plt.figure(figsize=(10, 5))
    shap.plots.beeswarm(shap_values=shap_exp, show=False)
    plt.title(
        "Distribuição de Impacto por Fator",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    fig.tight_layout()
    plt.close(fig)
    return fig


def _plot_shap_waterfall(
    shap_exp: shap.Explanation, risk: Literal["low", "uncertainty", "high"]
) -> plt.Figure:
    """
    Waterfall plot de um caso individual de alto risco.
    Pergunta respondida: "Qual o perfil do pedido que tem maior e menor risco de atrasar e aquele que pode ser imprevisível?"
    """
    base_val = shap_exp.base_values
    if len(base_val.shape) > 0:
        base_val = base_val[0]

    log_odds = base_val + shap_exp.values.sum(axis=1)
    probs = scipy.special.expit(log_odds).astype(np.float32)

    profiles = {
        "low": ["Baixo Risco", int(np.argmin(probs))],
        "uncertainty": ["Incerteza", int(np.abs(probs - 0.5).argmin())],
        "high": ["Alto Risco", int(np.argmax(probs))],
    }

    title, idx = profiles[risk]

    # Use subplots para ter controle total do objeto ax
    fig, ax = plt.subplots(figsize=(10, 5))
    plt.sca(ax)

    shap.plots.waterfall(shap_exp[idx], show=False)
    plt.title(f"{title} (Prob: {probs[idx]:.2f})", fontsize=14, pad=15)

    # Ajuste as margens para o CSS não cortar os nomes das features
    plt.subplots_adjust(left=0.3, right=0.9)

    plt.close(fig)

    return fig


def _plot_shap_heatmap(shap_exp: shap.Explanation, n_samples: int) -> plt.Figure:
    """
    Heatmap de padrões globais de impacto SHAP.
    Pergunta respondida: "Existem perfis de pedidos problemáticos?"
    """
    n_samples = min(n_samples, len(shap_exp))
    sample_idx = rng.choice(len(shap_exp), size=n_samples, replace=False)
    shap_sample = shap_exp[sample_idx]

    fig = plt.figure(figsize=(11, 7))
    shap.plots.heatmap(shap_sample, show=False)
    plt.title(
        f"Padrões de Impacto (Amostra: {n_samples})",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )
    fig.tight_layout()
    plt.close(fig)
    return fig


def generate_shap_plots(
    result: ModelResult, n_samples_heatmap: int = 500
) -> dict[str, plt.Figure]:
    """
    Executa toda a suite de visualização SHAP e retorna um dicionário de figuras.

    Returns:
        dict: { 'bar': fig, 'beeswarm': fig, 'waterfall': fig, 'heatmap': fig }
    """
    _shap_rcparams()
    shap_exp = _rename_shap_features(result.shap_values, result.feature_cols)

    plots = {
        "bar": _plot_shap_bar(shap_exp),
        "beeswarm": _plot_shap_beeswarm(shap_exp),
        "waterfall_low": _plot_shap_waterfall(shap_exp, "low"),
        "waterfall_uncertainty": _plot_shap_waterfall(shap_exp, "uncertainty"),
        "waterfall_high": _plot_shap_waterfall(shap_exp, "high"),
        "heatmap": _plot_shap_heatmap(shap_exp, n_samples_heatmap),
    }

    return plots


if __name__ == "__main__":
    df, _, _ = load_dataset(DATA_PATH)
    df_train, df_test, feature_cols = prepare_data(df, FEATURE_LABELS, CFG)
    best_features = extract_best_features(df_train, feature_cols)
    study = train_optuna_study(df_train, best_features, CFG)
    model_result = train_final_model(df_train, df_test, best_features, study, CFG)
    save_model_result(model_result, CFG)
