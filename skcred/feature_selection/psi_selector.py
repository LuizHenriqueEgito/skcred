class PSISelector(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        date_col: str,
        split_date,  # inclusivo
        threshold: float = 0.1,
        bins: int = 10,
        metadata_cols: list[str] = []
    ):
        'Remove colunas com PSI partindo de um ponto de corte threshold'
        self.date_col = date_col
        self.threshold = threshold
        self.bins = bins
        self.metadata_cols = metadata_cols
        self.split_date = split_date
        self.logger = FeatureLogger()

    def _psi_fn(self, base_vals, comp_vals):

        quantiles = np.quantile(base_vals, np.linspace(0, 1, self.bins + 1))
        quantiles = np.unique(quantiles)

        base_hist, _ = np.histogram(base_vals, bins=quantiles)
        comp_hist, _ = np.histogram(comp_vals, bins=quantiles)

        base_dist = base_hist / base_hist.sum()
        comp_dist = comp_hist / comp_hist.sum()

        base_dist = np.where(base_dist == 0, 1e-6, base_dist)
        comp_dist = np.where(comp_dist == 0, 1e-6, comp_dist)

        psi = np.sum((base_dist - comp_dist) * np.log(base_dist / comp_dist))

        return psi

    def fit(self, X, y=None):
        X = pl.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        baseline = X.filter(pl.col(self.date_col) <= self.split_date)
        comparison = X.filter(pl.col(self.date_col) > self.split_date)

        feature_cols = [
            c for c in X.columns
            if c not in self.metadata_cols
        ]
        psi_values = {}
        drop_cols = []
        for col in feature_cols:
            base_vals = baseline[col].drop_nulls().to_numpy()
            comp_vals = comparison[col].drop_nulls().to_numpy()
            if len(base_vals) == 0 or len(comp_vals) == 0:
                continue
            psi = self._psi_fn(base_vals, comp_vals) 
            psi_values[col] = psi
            if psi > self.threshold:
                drop_cols.append(col)

        self.psi_values_ = psi_values
        self.drop_cols_ = drop_cols
        self.logger.log(drop_cols, f"psi: {psi}")

        return self

    def transform(self, X):
        X = pl.DataFrame(X)
        return X.drop(self.drop_cols_)

    def get_feature_names_out(self, input_features=None):
        return [
            c for c in self.feature_names_in_
            if c not in self.drop_cols_
        ]