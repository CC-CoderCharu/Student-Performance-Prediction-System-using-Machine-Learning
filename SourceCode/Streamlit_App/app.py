import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
base_dir = os.path.dirname(os.path.abspath(__file__))
style_path = os.path.join(base_dir, "style.css")
if os.path.exists(style_path):
    with open(style_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
else:
    # Fallback to simple styling if file not found
    st.markdown("<style>body { font-family: sans-serif; }</style>", unsafe_allow_html=True)

# Helper function to load models and preprocessor
@st.cache_resource
def load_ml_components():
    proj_dir = os.path.dirname(base_dir)
    model_dir = os.path.join(proj_dir, "Model")
    
    preprocessor = joblib.load(os.path.join(model_dir, "preprocessor.joblib"))
    lr_model = joblib.load(os.path.join(model_dir, "linear_regression.joblib"))
    rf_model = joblib.load(os.path.join(model_dir, "random_forest.joblib"))
    gb_model = joblib.load(os.path.join(model_dir, "gradient_boosting.joblib"))
    
    return preprocessor, lr_model, rf_model, gb_model

try:
    preprocessor, lr_model, rf_model, gb_model = load_ml_components()
    models = {
        "Random Forest": rf_model,
        "Gradient Boosting": gb_model,
        "Linear Regression": lr_model
    }
except Exception as e:
    st.error(f"Error loading models or preprocessor. Have you run the training script? Detail: {e}")
    st.stop()

# Helper function to engineer features on the input dataframe
def engineer_features(data):
    df_feat = data.copy()
    # 1. Average grade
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
    # 5. Failures * absences interaction
    df_feat['failures_absences_interaction'] = df_feat['failures'] * df_feat['absences']
    
    return df_feat

# Get performance classification
def get_performance_details(grade):
    grade_val = float(grade)
    if grade_val >= 16:
        return "Excellent", "perf-excellent", "Student is performing exceptionally well. Encourage them to keep up the momentum!"
    elif grade_val >= 14:
        return "Good", "perf-good", "Student shows solid performance. Slight support in weaker areas can elevate them further."
    elif grade_val >= 12:
        return "Satisfactory", "perf-satisfactory", "Student is in the average performance tier. Targeted mentoring can boost their outcomes."
    elif grade_val >= 10:
        return "Pass", "perf-pass", "Student has barely passed. Immediate tutoring or structured study sessions are recommended."
    else:
        return "Fail", "perf-fail", "Student is at risk of academic failure. Direct academic intervention is critically required."

# App Title Area
st.markdown("""
<div style="text-align: center; margin-bottom: 25px;">
    <h1 class="gradient-text" style="font-size: 2.8rem; margin-bottom: 5px;">Student Performance Prediction System</h1>
    <p style="color: #94A3B8; font-size: 1.1rem; max-width: 800px; margin: 0 auto;">
        An enterprise-grade academic analytics platform powered by Machine Learning. Predict final student outcomes, analyze key risk factors, and conduct model comparisons.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar - Configuration and Inputs
st.sidebar.markdown("# ⚙️ Dashboard Controls")
selected_model_name = st.sidebar.selectbox("Choose Machine Learning Model", list(models.keys()))
active_model = models[selected_model_name]

st.sidebar.markdown("---")
st.sidebar.markdown("# 📊 Student Attributes Input")

# Collapsible Panels for Input organization
with st.sidebar.expander("📝 1. Academic Performance", expanded=True):
    g1_score = st.slider("First Period Grade (G1)", 0, 20, 12, help="Grade out of 20")
    g2_score = st.slider("Second Period Grade (G2)", 0, 20, 11, help="Grade out of 20")
    failures = st.selectbox("Past Class Failures", [0, 1, 2, 3], index=0, help="Number of past failed classes")
    study_time = st.selectbox(
        "Weekly Study Time", 
        options=[1, 2, 3, 4], 
        index=1,
        format_func=lambda x: {1: "< 2 hours", 2: "2 - 5 hours", 3: "5 - 10 hours", 4: "> 10 hours"}[x]
    )
    travel_time = st.selectbox(
        "Travel Time to School", 
        options=[1, 2, 3, 4], 
        index=0,
        format_func=lambda x: {1: "< 15 min", 2: "15 - 30 min", 3: "30 - 60 min", 4: "> 60 min"}[x]
    )

with st.sidebar.expander("👤 2. Demographic Details", expanded=False):
    school = st.radio("School", ["GP", "MS"], format_func=lambda x: "Gabriel Pereira (GP)" if x=="GP" else "Mousinho da Silveira (MS)")
    sex = st.radio("Sex", ["F", "M"], format_func=lambda x: "Female" if x=="F" else "Male")
    age = st.slider("Age", 15, 22, 17)
    address = st.radio("Address Type", ["U", "R"], format_func=lambda x: "Urban (U)" if x=="U" else "Rural (R)")
    famsize = st.radio("Family Size", ["GT3", "LE3"], format_func=lambda x: "Greater than 3" if x=="GT3" else "Less than or equal to 3")
    pstatus = st.radio("Parents Cohabitation Status", ["T", "A"], format_func=lambda x: "Together (T)" if x=="T" else "Apart (A)")
    medu = st.selectbox(
        "Mother's Education", [0, 1, 2, 3, 4], index=3,
        format_func=lambda x: {0:"None", 1:"Primary", 2:"5th-9th Grade", 3:"Secondary", 4:"Higher"}[x]
    )
    fedu = st.selectbox(
        "Father's Education", [0, 1, 2, 3, 4], index=2,
        format_func=lambda x: {0:"None", 1:"Primary", 2:"5th-9th Grade", 3:"Secondary", 4:"Higher"}[x]
    )
    mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"], index=4)
    fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"], index=4)
    reason = st.selectbox("Reason to Choose School", ["home", "reputation", "course", "other"], index=2)
    guardian = st.selectbox("Student Guardian", ["mother", "father", "other"], index=0)

with st.sidebar.expander("🍷 3. Social & Health Behavior", expanded=False):
    absences = st.slider("School Absences", 0, 93, 4, help="Number of days missed")
    health = st.slider("Current Health Status", 1, 5, 5, help="1: Very Bad, 5: Very Good")
    freetime = st.slider("Free Time after School", 1, 5, 3, help="1: Very Low, 5: Very High")
    goout = st.slider("Going Out with Friends", 1, 5, 3, help="1: Very Low, 5: Very High")
    dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1, help="1: Very Low, 5: Very High")
    walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1, help="1: Very Low, 5: Very High")

with st.sidebar.expander("🤝 4. Support & Extra-curriculars", expanded=False):
    schoolsup = st.radio("Extra Educational Support", ["yes", "no"], index=1)
    famsup = st.radio("Family Educational Support", ["yes", "no"], index=0)
    paid = st.radio("Extra Paid Classes", ["yes", "no"], index=1)
    activities = st.radio("Extra-curricular Activities", ["yes", "no"], index=0)
    nursery = st.radio("Attended Nursery School", ["yes", "no"], index=0)
    higher = st.radio("Wants to Take Higher Education", ["yes", "no"], index=0)
    internet = st.radio("Internet Access at Home", ["yes", "no"], index=0)
    romantic = st.radio("In a Romantic Relationship", ["yes", "no"], index=1)

# Tab Layout
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Single Student Predictor", 
    "📁 Batch Predictor", 
    "📈 Model Evaluation", 
    "📖 Project Report"
])

# ----------------- TAB 1: Single Predictor -----------------
with tab1:
    st.markdown("### 🎓 Academic Performance Prediction")
    
    # 1. Process inputs into dictionary
    input_data = {
        'school': school, 'sex': sex, 'age': age, 'address': address,
        'famsize': famsize, 'Pstatus': pstatus, 'Medu': medu, 'Fedu': fedu,
        'Mjob': mjob, 'Fjob': fjob, 'reason': reason, 'guardian': guardian,
        'traveltime': travel_time, 'studytime': study_time, 'failures': failures,
        'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid,
        'activities': activities, 'nursery': nursery, 'higher': higher,
        'internet': internet, 'romantic': romantic, 'famrel': 3, # default neutral
        'freetime': freetime, 'goout': goout, 'Dalc': dalc, 'Walc': walc,
        'health': health, 'absences': absences, 'G1': g1_score, 'G2': g2_score
    }
    
    # Create DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Apply Feature Engineering
    input_engineered = engineer_features(input_df)
    
    # Apply Preprocessor
    input_processed = preprocessor.transform(input_engineered)
    
    # Generate Prediction
    predicted_grade = active_model.predict(input_processed)[0]
    # Cap between 0 and 20
    predicted_grade = max(0.0, min(20.0, predicted_grade))
    
    # Render layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown(f"""
        <div class="glass-card">
            <h4 style="margin-top:0; color:#A5B4FC; font-weight:600;">Prediction Output ({selected_model_name})</h4>
            <p style="color:#94A3B8; font-size:0.9rem;">The grade is predicted on the Portuguese standard scale of 0 to 20.</p>
            <div class="metric-container">
                <div class="metric-item">
                    <div class="metric-value">{predicted_grade:.2f}</div>
                    <div class="metric-label">Predicted G3 Score</div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Display progress bar for grade
        st.progress(predicted_grade / 20.0)
        
        perf_name, perf_badge_class, perf_text = get_performance_details(predicted_grade)
        
        st.markdown(f"""
            <div style="margin-top: 15px;">
                <strong>Performance Tier:</strong> 
                <span class="perf-badge {perf_badge_class}">{perf_name}</span>
            </div>
            <div style="margin-top: 15px; padding: 12px; background: rgba(255,255,255,0.05); border-radius: 8px; font-size:0.9rem; color:#E2E8F0;">
                💡 <strong>Actionable Insight:</strong><br/>{perf_text}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="glass-card" style="height: 100%;">
            <h4 style="margin-top:0; color:#A5B4FC; font-weight:600;">Grade Progression Visualization</h4>
        """, unsafe_allow_html=True)
        
        # Plot Grade Progression (G1 -> G2 -> Predicted G3)
        fig, ax = plt.subplots(figsize=(6, 3.5), facecolor='none')
        ax.set_facecolor('none')
        
        periods = ['First Period (G1)', 'Second Period (G2)', 'Final Prediction (G3)']
        grades = [g1_score, g2_score, predicted_grade]
        
        # Plot line
        ax.plot(periods, grades, marker='o', color='#635BFF', linewidth=3, markersize=8, label='Grade Line')
        # Fill under curve
        ax.fill_between(periods, grades, color='#635BFF', alpha=0.2)
        
        # Set bounds and styling
        ax.set_ylim(0, 21)
        ax.set_ylabel("Grade Value (0-20)", color="#94A3B8")
        ax.tick_params(colors='#94A3B8')
        ax.spines['bottom'].set_color('#334155')
        ax.spines['left'].set_color('#334155')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, color='#ffffff', alpha=0.05, linestyle='--')
        
        for i, grade in enumerate(grades):
            ax.annotate(f"{grade:.2f}" if i==2 else f"{grade}", 
                        (periods[i], grades[i]), 
                        textcoords="offset points", 
                        xytext=(0,10), 
                        ha='center', 
                        color='#FFF', 
                        weight='bold')
            
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.markdown("### 📊 Factor Contribution Analysis")
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        st.markdown(f"""
        <div class="glass-card" style="text-align: center; padding: 15px;">
            <span style="font-size: 1.5rem;">📚</span>
            <h5 style="margin: 5px 0; color:#A5B4FC;">Study Habit Impact</h5>
            <p style="font-size: 1.6rem; font-weight:700; color:#818CF8; margin: 5px 0;">{study_time}/4</p>
            <span style="font-size: 0.8rem; color:#94A3B8;">Study Time Level</span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_b:
        st.markdown(f"""
        <div class="glass-card" style="text-align: center; padding: 15px;">
            <span style="font-size: 1.5rem;">⚠️</span>
            <h5 style="margin: 5px 0; color:#A5B4FC;">Failure History</h5>
            <p style="font-size: 1.6rem; font-weight:700; color:{'#34D399' if failures==0 else '#F87171'}; margin: 5px 0;">{failures}</p>
            <span style="font-size: 0.8rem; color:#94A3B8;">Past Failures Count</span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_c:
        st.markdown(f"""
        <div class="glass-card" style="text-align: center; padding: 15px;">
            <span style="font-size: 1.5rem;">🚨</span>
            <h5 style="margin: 5px 0; color:#A5B4FC;">Absence Risk</h5>
            <p style="font-size: 1.6rem; font-weight:700; color:{'#34D399' if absences<5 else '#F59E0B' if absences<15 else '#F87171'}; margin: 5px 0;">{absences}</p>
            <span style="font-size: 0.8rem; color:#94A3B8;">Absence Count</span>
        </div>
        """, unsafe_allow_html=True)

# ----------------- TAB 2: Batch Predictor -----------------
with tab2:
    st.markdown("### 📁 Batch Student Performance Prediction")
    st.markdown("Upload a CSV file containing student data to predict grades in bulk. Ensure the dataset matches the 32 feature columns of the original student performance dataset.")
    
    uploaded_file = st.file_uploader("Upload Student CSV File", type="csv")
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=";" if ";" in uploaded_file.getvalue().decode("utf-8").split("\n")[0] else ",")
            st.success(f"Successfully loaded {len(batch_df)} student records.")
            
            # Check target columns
            if 'G3' in batch_df.columns:
                target_vals = batch_df['G3']
                feats_df = batch_df.drop(columns=['G3'])
            else:
                target_vals = None
                feats_df = batch_df
                
            # Verify columns match (ignoring G3)
            # Engineer features
            feats_engineered = engineer_features(feats_df)
            
            # Preprocess
            feats_processed = preprocessor.transform(feats_engineered)
            
            # Predictions
            batch_preds = active_model.predict(feats_processed)
            batch_preds = np.clip(batch_preds, 0.0, 20.0)
            
            # Append predictions
            batch_results = batch_df.copy()
            batch_results['Predicted_G3'] = batch_preds
            
            # Summary Metrics
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Total Students Processed", len(batch_results))
            with c2:
                st.metric("Average Predicted Grade", f"{batch_preds.mean():.2f}")
            with c3:
                fail_rate = (batch_preds < 10.0).mean() * 100
                st.metric("Predicted Failure Rate (G3 < 10)", f"{fail_rate:.1f}%")
                
            # Download button
            csv_data = batch_results.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Predictions CSV",
                data=csv_data,
                file_name="student_g3_predictions.csv",
                mime="text/csv"
            )
            
            # Display results sample
            st.markdown("#### Sample Predictions (Top 10)")
            cols_to_show = ['age', 'studytime', 'failures', 'absences', 'G1', 'G2']
            if 'G3' in batch_df.columns:
                cols_to_show.append('G3')
            cols_to_show.append('Predicted_G3')
            st.dataframe(batch_results[cols_to_show].head(10).style.format({'Predicted_G3': '{:.2f}'}))
            
            # Histogram of predictions
            fig, ax = plt.subplots(figsize=(6, 3), facecolor='none')
            ax.set_facecolor('none')
            sns.histplot(batch_preds, bins=10, kde=True, color='#C084FC', ax=ax)
            ax.set_title("Distribution of Batch Predictions", color="#FFF")
            ax.set_xlabel("Predicted Grade", color="#94A3B8")
            ax.set_ylabel("Count", color="#94A3B8")
            ax.tick_params(colors='#94A3B8')
            ax.spines['bottom'].set_color('rgba(255,255,255,0.15)')
            ax.spines['left'].set_color('rgba(255,255,255,0.15)')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error processing batch file: {e}")
            st.info("Please verify the CSV column schema aligns with the student-mat.csv layout.")
    else:
        # Template download option
        st.markdown("#### Download CSV Schema Template")
        st.info("You can use a subset of the original student dataset (excluding G3 if desired) as a template.")
        orig_df = pd.read_csv(os.path.join(os.path.dirname(base_dir), "Dataset", "student-mat.csv"), sep=";")
        template_df = orig_df.drop(columns=['G3']).head(5)
        st.dataframe(template_df)
        csv_template = template_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Template CSV",
            data=csv_template,
            file_name="student_prediction_template.csv",
            mime="text/csv"
        )

# ----------------- TAB 3: Model Evaluation -----------------
with tab3:
    st.markdown("### 📈 Machine Learning Models Comparison")
    
    # Load metrics
    proj_dir = os.path.dirname(base_dir)
    metrics_csv_path = os.path.join(proj_dir, "Model", "model_metrics.csv")
    
    if os.path.exists(metrics_csv_path):
        metrics_df = pd.read_csv(metrics_csv_path)
        st.markdown("#### Model Performance Metrics on Test Set (20% Split)")
        st.table(metrics_df.style.format({
            'MAE': '{:.4f}',
            'MSE': '{:.4f}',
            'RMSE': '{:.4f}',
            'R2': '{:.4f}'
        }))
        
        # Plot metrics
        st.markdown("#### Performance Metric Charts")
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            fig, ax = plt.subplots(figsize=(6, 4.5), facecolor='none')
            ax.set_facecolor('none')
            sns.barplot(x='Model', y='MAE', data=metrics_df, palette='viridis', ax=ax)
            ax.set_title("Mean Absolute Error (MAE) - Lower is Better", color="#FFF")
            ax.set_xlabel("", color="#94A3B8")
            ax.set_ylabel("MAE", color="#94A3B8")
            ax.tick_params(colors='#94A3B8')
            ax.spines['bottom'].set_color('#334155')
            ax.spines['left'].set_color('#334155')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            
        with col_m2:
            fig, ax = plt.subplots(figsize=(6, 4.5), facecolor='none')
            ax.set_facecolor('none')
            sns.barplot(x='Model', y='R2', data=metrics_df, palette='coolwarm', ax=ax)
            ax.set_title("R² Score (Variance Explained) - Higher is Better", color="#FFF")
            ax.set_xlabel("", color="#94A3B8")
            ax.set_ylabel("R² Score", color="#94A3B8")
            ax.tick_params(colors='#94A3B8')
            ax.spines['bottom'].set_color('#334155')
            ax.spines['left'].set_color('#334155')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
            
        # Display Feature Importance and Scatter Plot
        st.markdown("#### Pipeline Plots from Notebook")
        col_img1, col_img2 = st.columns(2)
        
        nb_dir = os.path.join(proj_dir, "Notebook")
        fi_plot_path = os.path.join(nb_dir, "feature_importances.png")
        sc_plot_path = os.path.join(nb_dir, "actual_vs_predicted.png")
        
        with col_img1:
            if os.path.exists(fi_plot_path):
                st.image(fi_plot_path, caption="Feature Importance rankings from Random Forest Regressor.", use_container_width=True)
            else:
                st.info("Feature importance plot not found. Run the notebook to generate it.")
                
        with col_img2:
            if os.path.exists(sc_plot_path):
                st.image(sc_plot_path, caption="Actual vs. Predicted Grades on test set.", use_container_width=True)
            else:
                st.info("Actual vs. Predicted plot not found. Run the notebook to generate it.")
    else:
        st.warning("Model metrics data not found. Please run train.py first.")

# ----------------- TAB 4: Project Report -----------------
with tab4:
    st.markdown("### 📖 Academic Project Report Viewer")
    st.markdown("Read the comprehensive academic report directly inside the analytics interface. Navigate through chapters below.")
    
    proj_dir = os.path.dirname(base_dir)
    report_path = os.path.join(proj_dir, "Documentation", "project_report.md")
    
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_content = f.read()
            
        # Segment report chapters by header level 2 (## Chapter)
        chapters = report_content.split("\n## ")
        intro_part = chapters[0]
        
        chapter_titles = ["Introduction Overview"]
        chapter_contents = [intro_part]
        
        for ch in chapters[1:]:
            lines = ch.split("\n")
            title = lines[0].strip()
            content = "\n".join(lines[1:])
            chapter_titles.append(title)
            # Add header markdown back
            chapter_contents.append("## " + ch)
            
        selected_chapter = st.selectbox("Select Chapter to Read", chapter_titles)
        selected_idx = chapter_titles.index(selected_chapter)
        
        st.markdown("""<div class="glass-card" style="background: rgba(20, 16, 45, 0.5); padding: 35px;">""", unsafe_allow_html=True)
        st.markdown(chapter_contents[selected_idx])
        st.markdown("""</div>""", unsafe_allow_html=True)
    else:
        st.info("Project report Markdown file not found. Create Documentation/project_report.md to enable this interactive reader.")
