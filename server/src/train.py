import joblib
import pandas as pd

from src.federated_aggregator import FederatedAggregator
from src.neural_network import create_model

bank_a_weights = joblib.load(
    "../clients/bank_a/weights.joblib"
)

bank_b_weights = joblib.load(
    "../clients/bank_b/weights.joblib"
)

bank_c_weights = joblib.load(
    "../clients/bank_c/weights.joblib"
)

bank_d_weights = joblib.load(
    "../clients/bank_d/weights.joblib"
)

bank_e_weights = joblib.load(
    "../clients/bank_e/weights.joblib"
)

client_weights = [
    bank_b_weights,
    bank_b_weights,
    bank_c_weights,
    bank_d_weights,
    bank_e_weights
]


sample_counts = [
    260000,
    260000,
    260000,
    260000,
    260000
]

#Aggregate
aggregator = FederatedAggregator(
    client_weights,
    sample_counts
)

global_weights = aggregator.aggregate()

# Load test data:
df_test = pd.read_parquet(
    "../data/processed/test_imputed_20260304_v1.0.parquet"
)

X_test = df_test.drop(
    "is_default",
    axis=1
)

y_test = df_test["is_default"]

preprocessor = joblib.load(
    "src/global_preprocessor.joblib"
)

X_test = preprocessor.transform(X_test)

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()

##  Build global model:
global_model = create_model(
    X_test.shape[1]
)

global_model.set_weights(
    global_weights
)

## Predict:
probabilities = (
    global_model.predict(X_test).flatten()
)

predictions = (
    probabilities > 0.49
).astype(int)


# Save global model:
global_model.save(
    "src/global_fedavg_model.keras"
)

# Metrics:
from sklearn.metrics import (
    classification_report,
    roc_auc_score
)

print(
    classification_report(
        y_test,
        predictions
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(
        y_test,
        probabilities
    )
)
