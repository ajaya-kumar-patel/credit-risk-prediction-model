from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from src.encoder import TargetEncoder
from src.neural_network import create_model
import pandas as pd
import joblib


path = 'global_data/'
df = pd.read_parquet(path + 'train_outlier_treated_v1.0.parquet')
print('dataframe size: ',df.shape)

## Ordinal Columns
subgrades = ['A1','A2','A3','A4','A5',
             'B1','B2','B3','B4','B5',
             'C1','C2','C3','C4','C5',
             'D1','D2','D3','D4','D5',
             'E1','E2','E3','E4','E5',
             'F1','F2','F3','F4','F5',
             'G1','G2','G3','G4','G5']

ordinal_encoder = OrdinalEncoder(
    categories=[subgrades],
    dtype=int,
    handle_unknown='use_encoded_value',  # handles unknown categories
    unknown_value=-1                     # encodes unknowns as -1
)


ordinal_cols = ['sub_grade']

## one hot encoding
onehot_cols = ['application_type','home_ownership', 'initial_list_status']

#target encoder
te_cols = ['addr_state', 'verification_status', 'purpose']

## Numerical columns -> for standard scaller
numeric_cols = [
    'loan_amnt', 'term', 'int_rate', 'emp_length', 'annual_inc', 'dti', 'delinq_2yrs', 'inq_last_6mths', 'mths_since_last_delinq',
    'open_acc', 'pub_rec', 'revol_util', 'total_acc', 'tot_coll_amt', 'tot_cur_bal', 'open_acc_6m', 'open_act_il', 'open_il_12m', 
    'open_il_24m', 'mths_since_rcnt_il', 'total_bal_il', 'open_rv_12m', 'open_rv_24m', 'max_bal_bc', 'all_util', 'inq_fi',
    'total_cu_tl', 'inq_last_12m', 'acc_open_past_24mths', 'bc_util', 'mo_sin_old_il_acct', 'mo_sin_old_rev_tl_op',  'mo_sin_rcnt_rev_tl_op',
    'mo_sin_rcnt_tl', 'mort_acc', 'mths_since_recent_bc', 'mths_since_recent_inq', 'num_accts_ever_120_pd', 'num_actv_bc_tl', 
    'num_actv_rev_tl', 'num_bc_sats', 'num_bc_tl', 'num_il_tl', 'num_op_rev_tl', 'num_rev_accts', 'num_rev_tl_bal_gt_0', 'num_sats',
    'num_tl_90g_dpd_24m', 'num_tl_op_past_12m', 'pct_tl_nvr_dlq', 'percent_bc_gt_75', 'pub_rec_bankruptcies', 'tot_hi_cred_lim',
    'total_bal_ex_mort', 'total_bc_limit', 'total_il_high_credit_limit', 'issue_year', 'credit_history_length', 'fico_score'
]

print('Total columns: ', len(ordinal_cols)+len(onehot_cols)+len(numeric_cols)+len(te_cols))

X_train = df.drop('is_default', axis = 1)
y_train = df['is_default']
print(X_train.shape[1])

# ============================== 
#            Preprocessing
# ==============================

te_pipeline = Pipeline([
    ('te', TargetEncoder()),
    ('scaler', StandardScaler())
])


preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('ord', ordinal_encoder, ordinal_cols),
        ('ohe', OneHotEncoder(handle_unknown='ignore'), onehot_cols),

        # target encoding + scaling together
        ('te_state', te_pipeline, ['addr_state']),
        ('te_ver', te_pipeline, ['verification_status']),
        ('te_purpose', te_pipeline, ['purpose']),
    ],
    remainder='drop'
)

# preprocessor.fit(X_train)
preprocessor.fit(X_train, y_train)

joblib.dump(
    preprocessor,
    "src/global_preprocessor.joblib"
)

X_train = preprocessor.transform(X_train)
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

class_weight = {
    0: 1.0,
    1: 1.0
}

model = create_model(input_dim=X_train.shape[1])

model.fit(X_train,
          y_train,
          epochs=10,
          class_weight=class_weight,)

global_weights = model.get_weights()
joblib.dump(global_weights, "src/global_weights.joblib")
# print(weights)
