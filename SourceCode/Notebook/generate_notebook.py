import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
import os

def build_and_run_notebook():
    nb = nbf.v4.new_notebook()

    # Introduction Markdown
    intro_md = """# Student Performance Prediction System
This notebook outlines the complete Machine Learning lifecycle for predicting student academic performance. 
We will go through:
1. **Problem Understanding & Data Collection**
2. **Data Preprocessing** (Missing values, duplicate removal, outlier analysis)
3. **Exploratory Data Analysis (EDA)** (Univariate, Bivariate, and Correlation Analysis)
4. **Feature Engineering** (Deriving and scaling features)
5. **Model Building & Tuning** (Linear Regression, Random Forest, Gradient Boosting)
6. **Model Evaluation** (MAE, MSE, RMSE, R² Score comparison)
"""

    # Imports Code
    imports_code = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set style for plots
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
"""

    # Load data markdown
    load_md = """## Phase 1 & 2: Problem Understanding & Data Collection
The objective is to predict student academic performance (final grade `G3`) using attendance, assignment scores (approximated by `G1` and `G2`), and other demographics and social attributes.
We load the `student-mat.csv` dataset from the `Dataset` folder.
"""

    # Load data code
    load_code = """dataset_path = "../Dataset/student-mat.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}")

df = pd.read_csv(dataset_path, sep=";")
print(f"Dataset Shape: {df.shape}")
print("\\nDataset Attributes Overview:")
df.info()
"""

    # Preprocessing markdown
    preprocess_md = """## Phase 3: Data Preprocessing
We inspect the dataset for missing values, duplicates, and visualize the distribution of our target variable `G3` (Final Grade).
"""

    # Preprocessing code
    preprocess_code = """# Check for missing values
print("Total missing values:", df.isnull().sum().sum())

# Check for duplicates
print("Total duplicate rows:", df.duplicated().sum())

# Target variable distribution
plt.figure(figsize=(9, 5))
sns.histplot(df['G3'], bins=15, kde=True, color='royalblue')
plt.title("Distribution of Final Grades (G3)")
plt.xlabel("Grade (0 to 20)")
plt.ylabel("Number of Students")
plt.savefig("target_distribution.png", dpi=100)
plt.show()
"""

    # EDA Markdown
    eda_md = """## Phase 4: Exploratory Data Analysis (EDA)
We perform:
- **Univariate Analysis** on key indicators (like study time).
- **Bivariate Analysis** to see how attributes relate to `G3`.
- **Correlation Analysis** to discover linear relations.
"""

    # EDA Code 1
    eda_code1 = """# Univariate Analysis: Study Time
sns.countplot(x='studytime', data=df, palette='Set2')
plt.title("Distribution of Weekly Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)")
plt.xlabel("Weekly Study Time Level")
plt.ylabel("Number of Students")
plt.savefig("studytime_distribution.png", dpi=100)
plt.show()
"""

    # EDA Code 2
    eda_code2 = """# Bivariate Analysis: Grade vs Study Time and Grade vs Failures
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

sns.boxplot(x='studytime', y='G3', data=df, ax=axes[0], palette='pastel')
axes[0].set_title("Final Grade (G3) by Weekly Study Time")
axes[0].set_xlabel("Weekly Study Time Level")
axes[0].set_ylabel("Final Grade (G3)")

sns.boxplot(x='failures', y='G3', data=df, ax=axes[1], palette='coolwarm')
axes[1].set_title("Final Grade (G3) by Number of Failures")
axes[1].set_xlabel("Number of Past Failures")
axes[1].set_ylabel("Final Grade (G3)")

plt.tight_layout()
plt.savefig("bivariate_analysis.png", dpi=100)
plt.show()
"""

    # EDA Code 3
    eda_code3 = """# Correlation Analysis
numeric_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 
                'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2', 'G3']
corr_matrix = df[numeric_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, square=True)
plt.title("Correlation Matrix of Numerical Features")
plt.savefig("correlation_heatmap.png", dpi=100)
plt.show()
"""

    # Feature Engineering Markdown
    fe_md = """## Phase 5: Feature Engineering
We construct 5 new indicators:
1. `avg_grade`: Arithmetic mean of `G1` and `G2`.
2. `study_efficiency`: Ratio of study time to free time: `studytime / (freetime + 1)`.
3. `total_alc`: Combined alcohol consumption index: `Dalc + Walc`.
4. `academic_support`: Count of supporting indicators (`schoolsup`, `famsup`, `paid`).
5. `failures_absences_interaction`: Interaction product: `failures * absences`.
"""

    # Feature Engineering Code
    fe_code = """# Apply feature engineering
def engineer_features(data):
    df_feat = data.copy()
    # 1. Average grade of previous terms
    df_feat['avg_grade'] = (df_feat['G1'] + df_feat['G2']) / 2.0
    
    # 2. Study efficiency
    df_feat['study_efficiency'] = df_feat['studytime'] / (df_feat['freetime'] + 1.0)
    
    # 3. Total alcohol consumption
    df_feat['total_alc'] = df_feat['Dalc'] + df_feat['Walc']
    
    # 4. Support levels
    schoolsup_num = (df_feat['schoolsup'] == 'yes').astype(int)
    famsup_num = (df_feat['famsup'] == 'yes').astype(int)
    paid_num = (df_feat['paid'] == 'yes').astype(int)
    df_feat['academic_support'] = schoolsup_num + famsup_num + paid_num
    
    # 5. Failures * Absences interaction
    df_feat['failures_absences_interaction'] = df_feat['failures'] * df_feat['absences']
    
    return df_feat

df_engineered = engineer_features(df)
print("Engineered Features summary:")
df_engineered[['avg_grade', 'study_efficiency', 'total_alc', 'academic_support', 'failures_absences_interaction']].head()
"""

    # Model Building & Evaluation Markdown
    model_md = """## Phase 6 & 7: Model Building & Evaluation
We build a full machine learning preprocessing pipeline (scaling numerical variables and one-hot encoding categorical variables), partition the data into training (80%) and testing (20%) sets, train three models (Linear Regression, Random Forest, and Gradient Boosting), and calculate regression performance metrics (`MAE`, `MSE`, `RMSE`, `R2`).
"""

    # Model Building & Evaluation Code
    model_code = """# Split features and target
X = df_engineered.drop(columns=['G3'])
y = df_engineered['G3']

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

# Create pipeline transformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
    ]
)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit preprocessor
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# Retrieve features list
cat_encoder = preprocessor.named_transformers_['cat']
encoded_cat_names = cat_encoder.get_feature_names_out(categorical_cols)
all_feature_names = list(numerical_cols) + list(encoded_cat_names)

# Define regression models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_proc, y_train)
    y_pred = model.predict(X_test_proc)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'predictions': y_pred
    }

# Print metrics comparison
metrics_list = []
for name, metrics in results.items():
    metrics_list.append({
        'Model': name,
        'MAE': metrics['MAE'],
        'MSE': metrics['MSE'],
        'RMSE': metrics['RMSE'],
        'R2 Score': metrics['R2']
    })
df_metrics = pd.DataFrame(metrics_list)
print("Model Comparison Summary:")
df_metrics
"""

    # Feature Importance Code
    feat_code = """# Random Forest Feature Importance Visualization
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

top_features_to_plot = 12
plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices[:top_features_to_plot]], 
            y=np.array(all_feature_names)[indices[:top_features_to_plot]], 
            palette='crest_r')
plt.title("Feature Importance Analysis (Random Forest Regressor)")
plt.xlabel("Relative Importance Score")
plt.ylabel("Feature Attributes")
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=100)
plt.show()
"""

    # Predictions Scatter Code
    scatter_code = """# Scatter plot of Actual vs Predicted grades
plt.figure(figsize=(9, 5))
plt.scatter(y_test, results['Random Forest']['predictions'], alpha=0.75, color='darkcyan', edgecolor='k', label='Random Forest')
plt.plot([0, 20], [0, 20], color='crimson', linestyle='--', lw=2, label='Perfect Grade Prediction')
plt.title("Actual vs. Predicted Student Grades (G3) - Test Dataset")
plt.xlabel("Actual Grade (0-20)")
plt.ylabel("Predicted Grade (0-20)")
plt.xlim(0, 20)
plt.ylim(0, 20)
plt.legend()
plt.savefig("actual_vs_predicted.png", dpi=100)
plt.show()
"""

    # Add cells to notebook
    nb['cells'] = [
        nbf.v4.new_markdown_cell(intro_md),
        nbf.v4.new_code_cell(imports_code),
        nbf.v4.new_markdown_cell(load_md),
        nbf.v4.new_code_cell(load_code),
        nbf.v4.new_markdown_cell(preprocess_md),
        nbf.v4.new_code_cell(preprocess_code),
        nbf.v4.new_markdown_cell(eda_md),
        nbf.v4.new_code_cell(eda_code1),
        nbf.v4.new_code_cell(eda_code2),
        nbf.v4.new_code_cell(eda_code3),
        nbf.v4.new_markdown_cell(fe_md),
        nbf.v4.new_code_cell(fe_code),
        nbf.v4.new_markdown_cell(model_md),
        nbf.v4.new_code_cell(model_code),
        nbf.v4.new_code_cell(feat_code),
        nbf.v4.new_code_cell(scatter_code)
    ]

    notebook_file = "Student_Performance_Prediction_System/Notebook/student_performance_analysis.ipynb"
    with open(notebook_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook file: {notebook_file}")

    # Now execute the notebook using nbconvert's ExecutePreprocessor
    print("Executing notebook programmatically to capture and save outputs...")
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    
    with open(notebook_file, "r", encoding="utf-8") as f:
        nb_to_run = nbf.read(f, as_version=4)

    # Run relative to the notebook's directory so file loading works properly
    ep.preprocess(nb_to_run, {'metadata': {'path': 'Student_Performance_Prediction_System/Notebook'}})

    with open(notebook_file, "w", encoding="utf-8") as f:
        nbf.write(nb_to_run, f)
    print("Notebook executed and saved successfully with outputs.")

if __name__ == "__main__":
    build_and_run_notebook()
