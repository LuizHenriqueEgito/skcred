import polars as pl
import pandas as pd

from typing import TypeAlias

# criando o tipo dataframe que aceita pandas ou polars
DataFrame: TypeAlias = pd.DataFrame | pl.DataFrame
Series: TypeAlias = pd.Series | pl.Series


def is_pandas(df: DataFrame) -> bool:
    return isinstance(df, pd.DataFrame)

def is_polars(df: DataFrame) -> bool:
    return isinstance(df, pl.DataFrame)

def to_polars(df: DataFrame) -> pl.DataFrame:
    if is_polars(df):
        return df
    if is_pandas(df):
        return pl.from_pandas(df)
    raise TypeError("Unsupported dataframe type")

def to_output(df: pl.DataFrame, return_pandas: bool) -> DataFrame:
    if return_pandas:
        return df.to_pandas()
    return df
