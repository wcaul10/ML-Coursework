import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# load Data
df = pd.read_csv('CW1_train.csv')
df = df.dropna(subset=['outcome'])

# preprocessing
df = pd.get_dummies(df, columns=['cut', 'color', 'clarity'], drop_first=True)

X = df.drop(columns=['outcome'])
y = df['outcome']

# split 80/20
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=123)

# train with new slower learning strategy
gb_model = GradientBoostingRegressor(
    n_estimators=2000, 
    learning_rate=0.01, 
    max_depth=4, 
    subsample=0.8,
    random_state=123
)
gb_model.fit(X_train, y_train)

# evaluate
y_pred = gb_model.predict(X_val)
score = r2_score(y_val, y_pred)

print(f"New GB R2 score: {score:.5f}")

# Feature Importance graph
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': gb_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png') 

# Final Submission (if better than random forest and previous GB models)
if score > 0.457:
    real_test_df = pd.read_csv('CW1_test.csv')
    real_test_encoded = pd.get_dummies(real_test_df, columns=['cut', 'color', 'clarity'], drop_first=True)
    final_X_test = real_test_encoded.reindex(columns=X.columns, fill_value=0)
    
    final_predictions = gb_model.predict(final_X_test)
    pd.DataFrame({'yhat': final_predictions}).to_csv('CW1_submission_Final.csv', index=False)
    print("Success!")