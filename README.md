# credit-risk-prediction-model
credit risk modeling using federated learning

# Credit Default Prediction
## Project Overview
This project predicts whether a customer will default on a loan using a neural network model trained on historical credit data. The model is designed within a federated learning framework to preserve data privacy while enabling collaborative model training.


## Dataset
- Source: Lending Club Loan Data
- Dataset Link: https://www.kaggle.com/datasets/wordsforthewise/lending-club/data
- Records: 2.2+ million loan applications (or the number after your preprocessing)
- Features: 67 columns
- Target Variable: Loan Default Status (`is_default`)
- Description: Historical loan application, borrower, and repayment information collected by Lending Club.
  
## Requirements
Install required libraries:
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn

## Project Structure
## Project Structure

```text
credit-risk-prediction-model/
├── clients/
│   ├── bank_a/
│   ├── bank_b/
│   ├── bank_c/
│   ├── bank_d/
│   ├── bank_e/
│   ├── src/
│   │   ├── global_train.py
│   │   ├── neural_network.py
│   │   ├── preprocessor.py
│   │   └── encoder.py
│   └── run_all.py
│
├── server/
│   └── src/
│       ├── federated_aggregator.py
│       ├── train.py
│       ├── neural_network.py
│       └── global_fedavg_model.keras
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_split.ipynb
│   ├── 04_missing_value_imputation.ipynb
│   ├── 05_outlier_treatment.ipynb
│   ├── 06_feature_selection.ipynb
│   ├── 07_model_selection.ipynb
│   └── 08_model_evaluation.ipynb
│
├── models/
│   ├── lr_model_pipeline.joblib
│   ├── rf_model_pipeline.joblib
│   ├── xgboost_pipeline.joblib
│   └── feature_preprocessor.joblib
│
├── base_config.yaml
├── requirements.txt
├── README.md
└── LICENSE
```

### Folder Description
* **clients/** – Contains client-bank datasets, local training scripts, and model weights.
* **server/** – Implements federated aggregation (FedAvg) and global model training.
* **data/** – Stores raw and processed datasets.
* **notebooks/** – End-to-end data preprocessing, feature engineering, model training, and evaluation notebooks.
* **models/** – Saved machine learning pipelines and preprocessing artifacts.
* **src/** – Source code
* **base_config.yaml** – Global project configuration.
* **requirements.txt** – Python package dependencies.


## How to Run
### 1. Clone the Repository
```bash
git clone <repository-url>
```

### 2. Navigate to the Project Folder
```bash
cd project
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Initial Global Model
Navigate to the client folder and run:
```bash
cd client
python -m src.global_train
```
This step generates the initial global model weights and preprocesses the data.

### 5. Train All Client Banks
Inside the client folder, run:
```bash
python run_all.py
```
This step trains the local models for all participating banks and saves their weights.

### 6. Update the Global Preprocessor
Copy:
```text
global_preprocessor.joblib
```

to:
```text
server/src/
```

### 7. Train the Federated Server Model
Navigate to the server folder and run:
```bash
cd ../server
python -m src.train
```
This step aggregates the client models and generates the final global model.

### 8. Run the Evaluation Notebook
Open and run the notebook:
```bash
jupyter notebook credit_default_prediction.ipynb
```

The notebook loads the trained federated model and displays evaluation metrics, including Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrix, and visualizations.


## Model Performance
ROC-AUC: 0.735
Default Class Metrics:

* Precision: 0.43
* Recall: 0.61
* F1-Score: 0.50
* accuracy: 0.69

## Business Interpretation
The model identifies 61% of actual defaulters while maintaining a ROC-AUC of 0.735. The threshold was selected to prioritize detection of risky borrowers, which is important in credit risk assessment.

## Author
Ajaya Kumar Patel

