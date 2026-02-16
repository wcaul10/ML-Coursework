import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

# load & clean data
df = pd.read_csv('CW1_train.csv')
# filter out the negative values for the plots so they look nice
plot_df = df[df['outcome'] > 0].copy() 

#FIRST GRAPH - depth vs impact
# from feature importance I found that depth was a key feature
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x='depth', y='outcome', alpha=0.1)
plt.title('Relationship: Depth vs Outcome')
plt.xlabel('Depth')
plt.ylabel('Outcome')

# added a trend line to see if it's linear or not
sns.regplot(data=plot_df, x='depth', y='outcome', scatter=False, color='red', lowess=True)

plt.tight_layout()
plt.savefig('eda_depth_impact.png')


# SECOND GRAPH - predicted vs actual
df = df.dropna(subset=['outcome'])
df_enc = pd.get_dummies(df, columns=['cut', 'color', 'clarity'], drop_first=True)
X = df_enc.drop(columns=['outcome'])
y = df_enc['outcome']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=123)

gb = GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=123)
gb.fit(X_train, y_train)
y_pred = gb.predict(X_val)

plt.figure(figsize=(8, 8))
plt.scatter(y_val, y_pred, alpha=0.1, color='blue')
# plot the perfect diagonal line
p1 = max(max(y_pred), max(y_val))
p0 = min(min(y_pred), min(y_val))
plt.plot([p0, p1], [p0, p1], 'r--', label='Perfect Prediction')
plt.xlabel('Actual Outcome')
plt.ylabel('Predicted Outcome')
plt.title('Model Performance: Predicted vs Actual')
plt.legend()
plt.tight_layout()
plt.savefig('model_evaluation_truth.png')
