import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# load Data
df = pd.read_csv('CW1_train.csv')

# removes rows where 'outcome' is missing
df = df.dropna(subset=['outcome']) 

print("Data Stats:")
print(df['outcome'].describe())

# preprocessing
df = pd.get_dummies(df, columns=['cut', 'color', 'clarity'], drop_first=True)

X = df.drop(columns=['outcome'])
y = df['outcome']

# split data (80% Train, 20% Validation)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=123)

# train Random Forest
print("\nTraining Random Forest...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=123, n_jobs=-1)
rf_model.fit(X_train, y_train)

# evaluate
y_pred = rf_model.predict(X_val)
score = r2_score(y_val, y_pred)

print(f"Random forest R2 score: {score:.5f}")

# make submission file (only if score is better than my baseline linear regression model)
if score > 0.40:
    real_test_df = pd.read_csv('CW1_test.csv')
    categorical_cols = ['cut', 'color', 'clarity']
    real_test_encoded = pd.get_dummies(real_test_df, columns=categorical_cols, drop_first=True)
    
    # align columns
    final_X_test = real_test_encoded.reindex(columns=X.columns, fill_value=0)
    
    # predict
    final_predictions = rf_model.predict(final_X_test)
    
    # save
    pd.DataFrame({'yhat': final_predictions}).to_csv('CW1_submission_RF.csv', index=False)
    print("Success!")