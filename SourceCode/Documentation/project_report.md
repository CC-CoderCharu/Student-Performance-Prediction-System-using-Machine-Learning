# Student Performance Prediction System: Academic Report

**Course**: Machine Learning Project (CS-401)  
**Project Objective**: Predict student academic performance using attendance, assignment scores, internal assessments, and other academic indicators.  

---

## Chapter 1: Introduction

### 1.1 Background
In contemporary educational systems, predicting student academic performance has emerged as a critical instrument for enhancing educational quality and institutional efficacy. Traditionally, student evaluation has been reactive, identifying difficulties only after a student fails an exam or term. With the advent of Educational Data Mining (EDM) and Machine Learning (ML), institutions can transition from a reactive model to a proactive, preventative framework. By analyzing historical academic data, behavioral indicators, and socioeconomic factors, machine learning models can identify students at risk of academic failure or underperformance early in the academic cycle. This allows educators to design targeted interventions, distribute resources efficiently, and optimize pedagogical strategies.

Student performance is a multi-dimensional construct. It is influenced not only by direct academic variables—such as prior assessment scores—but also by family background, social habits, demographic factors, and psychological states. To model this complexity, a predictive system must ingest and synthesize heterogeneous data streams. Machine learning algorithms, particularly regression and ensemble models, are well-suited for this task because of their ability to capture non-linear interactions among diverse input attributes.

### 1.2 Problem Statement
Many educational institutions lack systematic, automated mechanisms to detect student academic difficulties before final examinations. While substantial data regarding attendance, family background, study habits, and periodic grades are collected, this data often remains siloed and underutilized. The core challenge is to construct a robust, interpretable, and high-accuracy machine learning system that can:
1. Ingest multidimensional student demographic, socio-behavioral, and academic history data.
2. Establish a clear quantitative mapping between these features and the student's final academic grade.
3. Provide real-time, actionable predictions that differentiate between high-achievers, average students, and students at risk of failing.
4. Highlight the key variables (e.g., study habits vs. class absences) that contribute to the prediction, enabling personalized student mentoring.

### 1.3 Objectives
The primary objectives of this project are:
- **Data Integration & Cleaning**: Retrieve, clean, and preprocess the standard student performance dataset, addressing potential anomalies, encoding categorical values, and normalizing numerical distributions.
- **Exploratory Data Analysis (EDA)**: Conduct a thorough analysis of the factors influencing student grades, using univariate, bivariate, and correlation techniques to expose underlying trends and social patterns.
- **Feature Engineering**: Derive new academic and behavioral indicators (e.g., study efficiency ratios, total alcohol consumption index) that enhance the predictive capacity of the machine learning models.
- **Model Development**: Train and tune three distinct machine learning algorithms—Linear Regression (as a baseline), Random Forest Regressor (an ensemble bagging model), and Gradient Boosting Regressor (an ensemble boosting model).
- **Comparative Evaluation**: Evaluate the models using rigorous regression metrics (MAE, MSE, RMSE, and $R^2$) to identify the optimal architecture for deployment.
- **Interactive Interface**: Deploy the chosen models in a premium, glassmorphic Streamlit web dashboard that supports both single-student predictions and batch file processing for institutional use.

---

## Chapter 2: Literature Review

### 2.1 Existing Approaches in Student Performance Prediction
Historically, predicting student performance relied heavily on statistical techniques such as ordinary least squares (OLS) linear regression and logistic regression. Early studies focused almost exclusively on cognitive factors, such as admission test scores and high school grade point averages (GPA). While these models provided basic interpretability, they failed to account for non-cognitive variables, such as family support, socioeconomic status, and behavioral factors, which frequently act as critical catalysts or inhibitors in a student's learning journey.

With the expansion of Educational Data Mining (EDM) in the early 2010s, researchers began adopting classification and regression trees (CART), Support Vector Machines (SVM), and Neural Networks. For example, Cortez and Silva (2008)—the creators of the dataset used in this project—demonstrated that predicting student grades is highly feasible using school reports and demographic data. Their work highlighted that while periodic test grades ($G1$ and $G2$) are the strongest predictors of final grades ($G3$), models that exclude these variables still yield valuable insights, particularly for early-stage forecasting where term grades are not yet available.

### 2.2 Socioeconomic and Behavioral Dimensions
Subsequent studies have highlighted the profound impact of social and behavioral attributes on learning outcomes. Research indicates that high rates of school absences and past class failures are the strongest non-academic indicators of student dropouts. Additionally, weekend and workday alcohol consumption, peer group influence (going out with friends), and family cohesion significantly correlate with student performance. 

For instance, students who report high weekend alcohol consumption often show a corresponding drop in weekly study time, leading to a higher rate of class failures. Conversely, extra-curricular support, parental education level (particularly maternal education, $Medu$), and a student's desire to pursue higher education ($higher$) act as strong positive contributors to academic success. Modern ML models must integrate these behavioral features alongside raw grades to provide a holistic view of the student.

### 2.3 Research Gaps and Project Context
While the literature contains numerous predictive models, a common gap is the lack of deployable, user-friendly interfaces for educators. Many models exist as static notebooks or academic publications without interactive dashboards. Furthermore, the mathematical interpretability of these models (such as feature importances in ensemble architectures) is rarely presented in an intuitive manner for non-technical users. This project bridges this gap by combining rigorous model evaluation with a highly interactive, enterprise-grade Streamlit web application.

---

## Chapter 3: Methodology

### 3.1 Dataset Description
The system is built using the **Student Performance Dataset** from the UCI Machine Learning Repository, specifically focusing on the mathematics course (`student-mat.csv`). The dataset contains records for 395 students across two secondary schools in Portugal: Gabriel Pereira (GP) and Mousinho da Silveira (MS). It consists of 33 attributes, which can be grouped into four categories:

1. **Demographics**: School, sex, age, address type (urban/rural), family size, and parental cohabitation status.
2. **Socioeconomic Status**: Mother's and father's education levels, parent occupations, choice of guardian, and reason for choosing the school.
3. **Behavioral & Personal Factors**: Travel time, weekly study time, past class failures, family relationships, free time, alcohol consumption, health status, and absences.
4. **Academic History**: First period grade ($G1$), second period grade ($G2$), and final grade ($G3$, which serves as our target variable). All grades range from 0 to 20.

### 3.2 Preprocessing Pipeline
To prepare the dataset for model training, a robust preprocessing pipeline is designed:
- **Null Value Inspection**: The dataset is verified for missing values. No null values were present in the source files, ensuring high data integrity.
- **Duplicate Removal**: Duplicate records are identified and removed (0 duplicates found).
- **Categorical Encoding**: Categorical features are encoded using `OneHotEncoder(drop='first')` to prevent the dummy variable trap. Features like `Mjob`, `Fjob`, `reason`, and `guardian` are mapped to multi-dimensional binary columns.
- **Feature Scaling**: Numerical columns (such as `age`, `absences`, `G1`, and `G2`) are standardized using `StandardScaler`, which transforms them to have a mean of 0 and a standard deviation of 1:
  $$z = \frac{x - \mu}{\sigma}$$
  This prevents attributes with larger magnitudes (e.g., absences, which range up to 93) from dominating the model weights.

### 3.3 Algorithms Used

#### 3.3.1 Linear Regression (Baseline)
Linear Regression models the relationship between a dependent variable $y$ (final grade $G3$) and a set of independent features $X$. The model is represented as:
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n + \epsilon$$
where $\beta_0$ is the intercept, $\beta_i$ are the regression coefficients, and $\epsilon$ represents the error term. The coefficients are optimized using Ordinary Least Squares (OLS), minimizing the residual sum of squares:
$$RSS = \sum_{i=1}^m (y_i - \hat{y}_i)^2$$
Linear Regression serves as our baseline model due to its high interpretability, though it assumes linear relationships between features and the target.

#### 3.3.2 Random Forest Regressor
Random Forest is an ensemble learning method that fits multiple decision trees on various sub-samples of the dataset and uses averaging to improve predictive accuracy and control over-fitting. For regression, the final prediction is the average of predictions from all individual trees:
$$\hat{y} = \frac{1}{B} \sum_{b=1}^B T_b(x)$$
where $B$ is the number of trees (set to 100 in our implementation) and $T_b(x)$ is the output of the $b$-th decision tree. Decision trees split the feature space recursively by minimizing the Mean Squared Error (MSE) at each node:
$$MSE_{node} = \frac{1}{N} \sum_{i \in node} (y_i - \bar{y}_{node})^2$$
Random Forest naturally handles non-linear interactions and categorical features without requiring strict scaling.

#### 3.3.3 Gradient Boosting Regressor
Gradient Boosting builds trees sequentially, with each new tree attempting to correct the errors (residuals) of the prior trees. Given a loss function $L(y, f(x))$, the algorithm minimizes the loss by adding weak learners:
$$f_m(x) = f_{m-1}(x) + \gamma_m h_m(x)$$
where $h_m(x)$ is a decision tree fit to the pseudo-residuals (negative gradient of the loss function):
$$r_{im} = -\left[\frac{\partial L(y_i, f(x_i))}{\partial f(x_i)}\right]_{f(x)=f_{m-1}(x)}$$
$\gamma_m$ is the step size (learning rate). In our implementation, we use 100 boosting stages with Least Squares loss, which focuses the learning on correcting large prediction errors.

---

## Chapter 4: Implementation

### 4.1 Exploratory Data Analysis (EDA) Insights
The EDA phase, executed within our Jupyter pipeline, revealed key characteristics of student grades:
1. **Target Distribution**: The distribution of $G3$ shows a strong bell curve centered around 10-11. However, a distinct peak occurs at 0. This indicates a subset of students who either dropped out, missed the final exam, or failed severely, presenting a classification challenge within the regression framework.
2. **Weekly Study Time**: A positive correlation exists between study time and final grades. Students studying $>5$ hours weekly show higher median scores and fewer failures than those studying $<2$ hours.
3. **Past Failures**: Bivariate boxplots show a strong negative impact from past class failures. Students with 1 or more past failures rarely achieve final grades above 12, highlighting this as a primary risk indicator.
4. **Correlation Heatmap**: The correlation matrix indicates that $G1$ and $G2$ have exceptionally high linear correlation coefficients with $G3$ ($r \approx 0.80$ and $r \approx 0.90$ respectively). Non-academic numerical features show weaker, yet significant correlations: absences ($r \approx -0.05$), studytime ($r \approx 0.10$), and failures ($r \approx -0.36$).

### 4.2 Feature Engineering Formulations
To capture complex patterns, five new engineered features were created:
1. **Average Grade (`avg_grade`)**: Represents the student's mid-term baseline:
   $$avg\_grade = \frac{G1 + G2}{2}$$
2. **Study Efficiency (`study_efficiency`)**: Ratio of weekly study time to free time, adding a smoothing factor to avoid division by zero:
   $$study\_efficiency = \frac{studytime}{freetime + 1}$$
3. **Total Alcohol Consumption (`total_alc`)**: Aggregates workday and weekend alcohol consumption:
   $$total\_alc = Dalc + Walc$$
4. **Academic Support Index (`academic_support`)**: Sums the affirmative indicators for extra help:
   $$academic\_support = \mathbb{I}(schoolsup=\text{'yes'}) + \mathbb{I}(famsup=\text{'yes'}) + \mathbb{I}(paid=\text{'yes'})$$
5. **Failures-Absences Interaction (`failures_absences_interaction`)**: Captures the compound risk of students who have both failed past classes and miss current school days:
   $$interaction = failures \times absences$$

### 4.3 Model Training and Parameter Settings
The dataset was split into an 80% training set (316 students) and a 20% test set (79 students) to ensure robust validation. The preprocessor and models were trained sequentially.
- **Preprocessor**: Scale standardizer fitted on training data, then applied to test data to prevent data leakage.
- **Random Forest**: Configured with 100 trees and `random_state=42` for reproducibility.
- **Gradient Boosting**: Configured with 100 trees, learning rate of 0.1, max depth of 3, and `random_state=42`.
- **Linear Regression**: Fitted using standard OLS settings.

All models and the fitted preprocessor were successfully saved as serialized `.joblib` files in the `Model/` directory.

---

## Chapter 5: Results and Discussion

### 5.1 Performance Metrics Comparison
Following the training pipeline, the models were evaluated on the independent test set. The results are summarized below:

| Model | Mean Absolute Error (MAE) | Mean Squared Error (MSE) | Root Mean Squared Error (RMSE) | $R^2$ Score (Variance Explained) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | 1.6272 | 5.8197 | 2.4124 | 0.7162 |
| **Gradient Boosting** | 1.1957 | 3.7853 | 1.9456 | 0.8154 |
| **Random Forest** | **1.1441** | **3.5784** | **1.8917** | **0.8255** |

### 5.2 Comparative Analysis
- **Random Forest** achieved the highest performance across all metrics, yielding an $R^2$ score of **0.8255** and an RMSE of **1.8917**. This indicates that the Random Forest model explains approximately 82.5% of the variance in final student grades, with an average prediction error of less than 1.2 grade points on the 20-point scale.
- **Gradient Boosting** performed comparatively well ($R^2 = 0.8154$, RMSE = 1.9456), slightly trailing Random Forest. This indicates that ensemble tree methods are effective at handling the non-linear thresholds and interactions within the dataset (such as the impact of alcohol consumption combined with high absences).
- **Linear Regression** performed the poorest ($R^2 = 0.7162$, RMSE = 2.4124). While still capturing the general grade trend due to the strong linear relationships of G1 and G2, its higher error rate reflects its inability to fit localized non-linearities in socio-behavioral attributes.

### 5.3 Feature Importance Analysis
Analyzing the Random Forest model's feature importances reveals the key drivers behind student performance predictions:
1. **Second Period Grade ($G2$)**: 52.45% importance.
2. **Average Grade (`avg_grade`)**: 27.96% importance.
3. **School Absences (`absences`)**: 10.67% importance.
4. **School Choice Reason - Home (`reason_home`)**: 1.48% importance.
5. **Age (`age`)**: 1.29% importance.

These results indicate that prior academic performance ($G2$ and `avg_grade`) accounts for over 80% of the model's predictive weight. This aligns with educational literature: current performance remains the strongest indicator of final success. However, student absences represent the third most critical factor (10.67%), proving that attendance plays a vital role in determining final grades. Behavioral and demographic variables (like reason for choosing school, age, and health) account for the remaining marginal weights.

---

## Chapter 6: Conclusion and Future Scope

### 6.1 Conclusions
This project successfully developed and evaluated a Student Performance Prediction System using the complete Machine Learning lifecycle. By applying robust feature engineering, we constructed meaningful indicators that combined academic trends with social and behavioral habits. 

Our comparative analysis proved that ensemble tree models, particularly **Random Forest Regressor**, provide superior accuracy ($R^2 = 0.8255$) compared to standard linear baselines. Furthermore, the integration of these models into a glassmorphic Streamlit web application bridges the gap between academic machine learning and institutional deployment, providing educators with a functional, real-time diagnostic dashboard to support student success.

### 6.2 Future Scope
Future improvements to this system could include:
1. **Multi-Course Integration**: Expanding the model to predict performance across multiple subjects (e.g., Portuguese language, sciences) simultaneously.
2. **Temporal Tracking**: Incorporating longitudinal student data across multiple academic years to predict performance trends over a student's entire educational career.
3. **Deep Learning Architectures**: Utilizing neural networks to capture more complex, non-linear interactions in larger student cohorts.
4. **Early-Stage Predictors (Excluding G1/G2)**: Developing separate models that exclude midterm grades to allow for early risk identification before the first term exams are held.

---

## References
1. Cortez, P., & Silva, A. M. (2008). *Using Data Mining to Predict Secondary School Student Performance*. In EUROSIS (pp. 5-12).
2. Romero, C., & Ventura, S. (2010). *Educational Data Mining: A Review of the State of the Art*. IEEE Transactions on Systems, Man, and Cybernetics, 40(6), 601-618.
3. Baker, R. S., & Yacef, K. (2009). *The State of Educational Data Mining in 2009*. Journal of Educational Data Mining, 1(1), 3-17.
4. UCI Machine Learning Repository. *Student Performance Data Set*. [https://archive.ics.uci.edu/ml/datasets/student+performance](https://archive.ics.uci.edu/ml/datasets/student+performance).
