import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# load data
df = pd.read_csv('CW1_train.csv')
df = df.dropna(subset=['outcome'])

# preprocessing
# One-Hot encode
df = pd.get_dummies(df, columns=['cut', 'color', 'clarity'], drop_first=True)

X = df.drop(columns=['outcome'])
y = df['outcome']

# split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=123)

# train gradient boosting 
print("Training GB Model...")
gb_model = GradientBoostingRegressor(
    n_estimators=500, 
    learning_rate=0.05, 
    max_depth=5,
    random_state=123
)
gb_model.fit(X_train, y_train)

# evaluate
y_pred = gb_model.predict(X_val)
score = r2_score(y_val, y_pred)

print(f"GB R2 score: {score:.5f}")

# submission for if it beats random forest score
if score > 0.45:
    real_test_df = pd.read_csv('CW1_test.csv')
    real_test_encoded = pd.get_dummies(real_test_df, columns=['cut', 'color', 'clarity'], drop_first=True)
    final_X_test = real_test_encoded.reindex(columns=X.columns, fill_value=0)
    
    final_predictions = gb_model.predict(final_X_test)
    pd.DataFrame({'yhat': final_predictions}).to_csv('CW1_submission_GB.csv', index=False)
    print("Success!")