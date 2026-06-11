from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np


class TargetEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, smoothing=10):
        self.smoothing = smoothing

    def fit(self, X, y):

        # Convert DataFrame/Series/array safely to 1D
        X = pd.Series(np.asarray(X).ravel())

        self.global_mean = y.mean()

        stats = pd.DataFrame({
            'category': X,
            'target': y
        }).groupby('category')['target']

        means = stats.mean()
        counts = stats.count()

        # Smoothed target encoding
        self.mapping = (
            (means * counts + self.global_mean * self.smoothing)
            / (counts + self.smoothing)
        )

        return self

    def transform(self, X):

        # Convert DataFrame/Series/array safely to 1D
        X = pd.Series(np.asarray(X).ravel())

        encoded = (
            X.map(self.mapping)
             .fillna(self.global_mean)  # unseen categories
             .to_numpy()
             .reshape(-1, 1)
        )

        return encoded

    def get_feature_names_out(self, input_features=None):

        if input_features is None:
            return np.array(['target_encoded'])

        return np.array(input_features)