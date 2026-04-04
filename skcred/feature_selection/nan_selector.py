class RemoveHighNaN(BaseEstimator, TransformerMixin):
    'Remove colunas com muitos nans utilizando um threshold como ponto de corte'
    def __init__(self, threshold=0.5, metadata_cols: list[str] = []):
        self.threshold = threshold
        self.logger = FeatureLogger()
        self.metadata_cols = metadata_cols

    def fit(self, X, y=None):
        X = pl.DataFrame(X)
        n = X.height
        self.feature_names_in_ = list(X.columns)
        # removendo as colunas de metadata
        cols = [col for col in X.columns if col not in self.metadata_cols]
        nan_ratio = (
            # calcula o percentual de missing
            X.select([(pl.col(c).null_count() / n).alias(c) for c in cols])
        )
        # dropa quem não passa pelo threshold
        drop = [c for c in cols if nan_ratio[0, c] > self.threshold]
        self.logger.log(drop, "high_nan")
        self.drop_cols_ = drop
        return self

    def transform(self, X):
        X = pl.DataFrame(X)
        return X.drop(self.drop_cols_)

    def get_feature_names_out(self, input_features=None):
        return [
            c for c in self.feature_names_in_
            if c not in self.drop_cols_
        ]