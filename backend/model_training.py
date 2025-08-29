import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# Create directories if they don't exist
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("Loading and preprocessing the Forest Fires dataset...")

# Load the dataset
# For this example, we'll download it directly
# url = "https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv"
df = pd.read_csv("forestfires.csv")

print(f"Dataset shape: {df.shape}")
print("\nFirst few rows of the dataset:")
print(df.head())

print("\nData information:")
print(df.info())

print("\nSummary statistics:")
print(df.describe())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Preprocess categorical features (month, day)
print("\nPreprocessing categorical features...")
# One-hot encode month and day
encoder = OneHotEncoder(sparse_output=False, drop='first')
categorical_features = encoder.fit_transform(df[['month', 'day']])
categorical_df = pd.DataFrame(
    categorical_features, 
    columns=[f"{col}_{cat}" for i, col in enumerate(['month', 'day']) 
             for cat in encoder.categories_[i][1:]]
)

# Apply logarithmic transformation to the area column
print("\nApplying logarithmic transformation to the area column...")
df['log_area'] = np.log(df['area'] + 1)

# Feature selection - using key climate variables as mentioned
selected_features = ['temp', 'RH', 'wind', 'rain']
print(f"\nSelected features: {selected_features}")

# Combine selected features with encoded categorical features
X = pd.concat([df[selected_features].reset_index(drop=True), categorical_df.reset_index(drop=True)], axis=1)
y = df['log_area']

# Feature importance using correlation matrix
print("\nFeature correlation with target (log_area):")
correlation = df[selected_features + ['log_area']].corr()['log_area'].drop('log_area')
print(correlation)

# Visualize correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(df[selected_features + ['log_area']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('data/correlation_matrix.png')
print("Correlation matrix saved as 'data/correlation_matrix.png'")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVR model with hyperparameter tuning
print("\nTraining SVR model with hyperparameter tuning...")
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.1, 0.01],
    'kernel': ['rbf', 'linear']
}

grid_search = GridSearchCV(
    SVR(), 
    param_grid, 
    cv=5, 
    scoring='neg_mean_squared_error',
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

# Best model
best_svr = grid_search.best_estimator_
print(f"\nBest parameters: {grid_search.best_params_}")

# Evaluate model performance
y_pred = best_svr.predict(X_test_scaled)

# Convert back from log scale for interpretability
y_test_original = np.exp(y_test) - 1
y_pred_original = np.exp(y_pred) - 1

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae_original = mean_absolute_error(y_test_original, y_pred_original)
rmse_original = np.sqrt(mean_squared_error(y_test_original, y_pred_original))

print("\nModel Evaluation (on log scale):")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

print("\nModel Evaluation (on original scale):")
print(f"MAE: {mae_original:.4f}")
print(f"RMSE: {rmse_original:.4f}")

# Save the model and scaler
print("\nSaving the model and preprocessing components...")
joblib.dump(best_svr, 'models/svr_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(encoder, 'models/encoder.pkl')
joblib.dump(selected_features, 'models/selected_features.pkl')

# Save feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': np.abs(correlation.tolist() + [0] * (len(X.columns) - len(correlation)))
}).sort_values('Importance', ascending=False)

feature_importance.to_csv('data/feature_importance.csv', index=False)
print("Feature importance saved as 'data/feature_importance.csv'")

# Visualize predictions vs actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual log(area+1)')
plt.ylabel('Predicted log(area+1)')
plt.title('Actual vs Predicted Burned Area (log scale)')
plt.tight_layout()
plt.savefig('data/prediction_vs_actual.png')
print("Prediction vs actual plot saved as 'data/prediction_vs_actual.png'")

print("\nModel training and evaluation completed successfully!")