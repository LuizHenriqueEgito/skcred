import polars as pl

class FeatureLogger:
    'Faz o rastreio de onde cada feature foi dropada.'
    def __init__(self):
        self.logs = []

    def log(self, features, reason):
        if isinstance(features, str):
            features = [features]

        for feature in features:
            self.logs.append(
                {"feature": feature, "reason": reason}
            )

    def to_dataframe(self):
        return pl.DataFrame(self.logs)