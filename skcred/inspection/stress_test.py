import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
from typing import Callable
from ..utils.dataframe_handler import (
    DataFrame,
    Series,
    to_polars,
    to_output,
    is_pandas
)

def stress_test(
    model,
    X: DataFrame,
    y: Series,
    features_group: dict[str, list[str]],
    metric_fn: Callable[[float, float], float]
) -> DataFrame:

    '''
    Testa o impacto de degradação de grupos de features.

    Parameters
    ----------
    model : modelo com .predict()
    X : DataFrame (pandas ou polars)
    y : Series (pandas ou polars)
    features_group : dict[str, list[str]]
        {"origem_A": ["f1", "f2"], ...}
    metric_fn : função de métrica (y_true, y_pred) -> float

    Returns
    -------
    DataFrame com impacto por grupo
    '''
    # verificações iniciais
    _return_pandas = is_pandas(X)
     # convete para polars pois só vou trabalhar com polars
    X = pl.DataFrame(X)
    y = pl.Series(y)

    # baseline
    y_pred = model.predict_proba(X)[:, 1]
    baseline = metric_fn(y, y_pred)
    
    results = []

    for origin, cols in features_group.items():

        # shuffle
        X_clone = X.clone()

        X_clone = X_clone.with_columns([
            pl.col(col).sample(fraction=1.0, shuffle=True) for col in cols
        ])
        y_pred = model.predict(X_clone)
        score_shuffle = metric_fn(y, y_pred)

        results.append({
            "group": origin,
            "scenario": "shuffle",
            "score": score_shuffle,
            "delta": baseline - score_shuffle
        })

        # null
        X_clone = X.clone()

        X_clone = X_clone.with_columns([
            pl.lit(None).alias(col) for col in cols
        ])
        
        y_pred = model.predict(X_clone)
        score_null = metric_fn(y, y_pred)

        results.append({
            "group": origin,
            "scenario": "null",
            "score": score_null,
            "delta": baseline - score_null
        })

    result_df = pl.DataFrame(results)

    result_df = result_df.with_columns(
        pl.lit(baseline).alias("baseline")
    )

    return to_output(result_df, _return_pandas)

def plot_stress_test(df: DataFrame) -> None:
    df = pd.DataFrame(df)
    df_pivot = df.pivot(
        values='delta',
        index='group',
        columns='scenario'
    )

    fig, ax = plt.subplots()
    df_pivot.plot(kind='bar', ax=ax)
    ax.set_title("Stress Test")
    ax.set_xlabel("Grupo de features")
    ax.set_ylabel("Delta (↓ metric)")
    ax.grid(True, linestyle=':')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    plt.show()