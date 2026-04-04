class HighCorrelationSelector(BaseEstimator, TransformerMixin):
    'Remove colunas com alta correlação.'
    def __init__(
        self,
        threshold: float = 0.9,
        method: str = "pearson",
        metadata_cols: list[str] = []
    ):
        self.threshold = threshold
        self.method = method
        self.logger = FeatureLogger()
        self.metadata_cols = metadata_cols

    def fit(self, X, y=None):

        X = pl.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        cols = [col for col in X.columns if col not in self.metadata_cols]

        # matriz de correlação
        corr = X.to_pandas().corr(method=self.method).to_numpy()

        # triangular superior
        upper = np.triu(np.abs(corr), k=1)

        drop = [
            cols[i]
            for i in range(len(cols))
            if np.any(upper[:, i] > self.threshold)
        ]

        self.drop_cols_ = drop
        self.logger.log(drop, f"high_correlation_{self.method}")

        return self

    def transform(self, X):
        X = pl.DataFrame(X)
        return X.drop(self.drop_cols_)

    def get_feature_names_out(self, input_features=None):
        return [
            c for c in self.feature_names_in_
            if c not in self.drop_cols_
        ]