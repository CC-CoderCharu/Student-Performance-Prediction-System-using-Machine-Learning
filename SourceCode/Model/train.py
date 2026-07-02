import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load data
dataset_path = "Student_Performance_Prediction_System/Dataset/student-mat.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}")

df = pd.read_csv(dataset_path, sep=";")
print(f"Loaded dataset with shape: {df.shape}")

# 2. Feature Engineering function
def engineer_features(data):
    df_feat = data.copy()
    # Calculate average grade from G1 and G2
    df_feat['avg_grade'] = (df_feat['G1'] + df_feat['G2']) / 2.0
    
    # Study efficiency: weekly study time divided by free time (avoid division by zero)
    df_feat['study_efficiency'] = df_feat['studytime'] / (df_feat['freetime'] + 1.0)
    
    # Total alcohol consumption (weekday + weekend)
    df_feat['total_alc'] = df_feat['Dalc'] + df_feat['Walc']
    
    # Academic support indicator: sum of binary supports (yes=1, no=0)
    schoolsup_num = (df_feat['schoolsup'] == 'yes').astype(int)
    famsup_num = (df_feat['famsup'] == 'yes').astype(int)
    paid_num = (df_feat['paid'] == 'yes').astype(int)
    df_feat['academic_support'] = schoolsup_num + famsup_num + paid_num
    
    # Interaction between failures and absences
    df_feat['failures_absences_interaction'] = df_feat['failures'] * df_feat['absences']
    
    return df_feat

df_engineered = engineer_features(df)
print(f"Shape after feature engineering: {df_engineered.shape}")

# 3. Define feature columns
target_col = 'G3'
X = df_engineered.drop(columns=[target_col])
y = df_engineered[target_col]

# Define types of features
categorical_cols = [
    'school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 
    'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 
    'nursery', 'higher', 'internet', 'romantic'
]

numerical_cols = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 
    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 
    'G1', 'G2', 'avg_grade', 'study_efficiency', 'total_alc', 
    'academic_support', 'failures_absences_interaction'
]

# 4. Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
    ]
)

# 5. Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Fit the preprocessor on training data
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# Get feature names after transformation for analysis
cat_encoder = preprocessor.named_transformers_['cat']
encoded_cat_names = cat_encoder.get_feature_names_out(categorical_cols)
all_feature_names = list(numerical_cols) + list(encoded_cat_names)

print(f"Number of preprocessed features: {len(all_feature_names)}")

# 6. Model Training & Evaluation
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = []

print("\n--- Model Evaluation Results ---")
for name, model in models.items():
    # Fit model
    model.fit(X_train_proc, y_train)
    
    # Predict
    y_pred = model.predict(X_test_proc)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    })
    
    print(f"\nModel: {name}")
    print(f"  MAE : {mae:.4f}")
    print(f"  MSE : {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2  : {r2:.4f}")
    
    # Save the model
    model_filename = f"Student_Performance_Prediction_System/Model/{name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_filename)
    print(f"  Saved to {model_filename}")

# Save the preprocessor
preprocessor_filename = "Student_Performance_Prediction_System/Model/preprocessor.joblib"
joblib.dump(preprocessor, preprocessor_filename)
print(f"\nPreprocessor pipeline saved to {preprocessor_filename}")

# Save metrics report as csv
df_results = pd.DataFrame(results)
df_results.to_csv("Student_Performance_Prediction_System/Model/model_metrics.csv", index=False)
print("Metrics saved to Student_Performance_Prediction_System/Model/model_metrics.csv")

# Print top features from Random Forest
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

print("\n--- Top 10 Feature Importances (Random Forest) ---")
for f in range(10):
    idx = indices[f]
    print(f"{f+1}. {all_feature_names[idx]}: {importances[idx]:.4f}")
