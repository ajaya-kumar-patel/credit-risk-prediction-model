#train.py
from src.neural_network import create_model
import pandas as pd
import numpy as np
import joblib

import yaml
with open("client_config.yaml", "r") as file:
    config = yaml.safe_load(file)


#Each bank loads the same preprocessor
preprocessor = joblib.load(
    "src/global_preprocessor.joblib"
)

global_weights = joblib.load(
    "src/global_weights.joblib"
)

path = 'bank_b/data/'
df = pd.read_csv(path+'dataset_bank_b.csv')

X_local = df.drop('is_default', axis = 1)
X_local = preprocessor.transform(X_local)

if hasattr(X_local, "toarray"):
    X_local = X_local.toarray()

y_local = df['is_default']

# # ============================
model = create_model(input_dim=X_local.shape[1])

model.set_weights(global_weights)

model.fit(X_local,
          y_local,
          epochs= config['nnParameters']['epochs'],
          class_weight = config["nnParameters"]["class_weight"]
          )

weights = model.get_weights()
joblib.dump(weights, "bank_b/weights.joblib")
print(weights)