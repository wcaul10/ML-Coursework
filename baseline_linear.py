import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# load the training data
df = pd.read_csv('CW1_train.csv')

# preprocessing/cleaning
categorical_cols = ['cut', 'color', 'clarity']

# convert text categories into numbers - one hot encoding
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

X = df.drop(columns=['outcome'])
y = df['outcome']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=123)

# train the model (linear regression)
model = LinearRegression()
model.fit(X_train, y_train)

# evaluate performance
y_pred = model.predict(X_val)

# calculate the R2 score
score = r2_score(y_val, y_pred)

print(f"Baseline model R2 score: {score:.5f}")

# generate the final submission file 
real_test_df = pd.read_csv('CW1_test.csv')
real_test_encoded = pd.get_dummies(real_test_df, columns=categorical_cols, drop_first=True)

# filling missing with 0.
final_X_test = real_test_encoded.reindex(columns=X.columns, fill_value=0)

# final predictions
final_predictions = model.predict(final_X_test)

# save to CSV
output = pd.DataFrame({'yhat': final_predictions})
output.to_csv('CW1_submission_K24059225.csv', index=False)
print("Submission file created successfully.")