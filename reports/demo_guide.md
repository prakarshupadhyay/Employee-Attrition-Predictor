# Four-Presenter Live Demonstration Guide — AttritionAI (Project ID: 104)

**University Machine Learning Mini Project — Project ID 104**  
**Launch Command (before presentation):**
```powershell
cd "E:\College Projects\Employee-Attrition-Predictor"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Presenter 1 — Om Pandey (Dataset Research, Problem Statement & Documentation)

**Pages Used:** `About Project` → `Overview`

### Speaking Points
1. *"Hello everyone. Today our team is presenting **AttritionAI (Project ID 104)**, an educational machine learning project that predicts whether an employee is likely to leave a company."*
2. *"Employee attrition means employees leaving an organization, which increases hiring and training costs. We used the IBM HR dataset containing **1,470 employees** and **35 columns**."*
3. *(Show **Overview**)*: *"On the Overview page, **1,233 employees (`83.88%`)** stayed and **237 (`16.12%`)** left—meaning the dataset is imbalanced (about 5.2 to 1)."*
4. *"Because predicting HR outcomes is sensitive, this tool is strictly an educational ML project, not a real-world HR decision system."*

---

## Presenter 2 — Sparsh Agrawal (Preprocessing, Feature Engineering, EDA & Visualizations)

**Pages Used:** `Dataset & Analysis`

### Speaking Points
1. *(Open **Dataset & Analysis** → **Dataset Overview**)*: *"We verified 0 missing values and 0 duplicate rows. Out of 34 original predictor columns, we excluded ID/constant columns (`EmployeeNumber`, `EmployeeCount`, `StandardHours`, `Over18`) and sensitive demographic columns (`Age`, `Gender`, `MaritalStatus`), leaving **27 model input features**."*
2. *(Open **Dataset Explorer**)*: *"Users can filter by Department, Job Role, Attrition, or Overtime, reset filters, and download filtered records as a CSV without changing the original dataset."*
3. *(Open **Exploratory Data Analysis**)*: *"Looking strictly at the **1,176-employee training data**, employees working **Overtime** had a higher observed attrition rate than those without overtime, and newer employees (`0–1` years) or lower income groups also had higher attrition rates. These are observed statistical patterns, not proof of causation."*

---

## Presenter 3 — Prakarsh Upadhyay (Team Lead, Core ML Implementation & Integration)

**Pages Used:** `About Project` → `Model Comparison`

### Speaking Points
1. *(Show **About Project** workflow)*: *"Our 7-step workflow splits the data 80/20 stratified (**1,176 training / 294 test**), fits preprocessing (`StandardScaler` for Logistic Regression & KNN, `OneHotEncoder` for categories) strictly on training data inside cross-validation folds, and adds 4 tenure ratio features tested in CV."*
2. *(Open **Model Comparison**)*: *"We compared six models: Dummy Classifier (baseline that always predicts stay = `84.01%` accuracy, `0%` recall), Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and K-Nearest Neighbors."*
3. *"We selected **Logistic Regression** because it achieved the highest 5-fold cross-validation **Average Precision (`0.6494`)**, which matters most when the leaving class is small (`16.12%`). On the 294-employee test data using threshold `0.37`, it reached `86.39%` accuracy, `0.8011` ROC-AUC, and `0.5815` Average Precision."*

---

## Presenter 4 — Shivam Gupta (Algorithms, Evaluation, Testing & Live App Demo)

**Pages Used:** `Model Comparison` (Confusion Matrix & Global SHAP) → `Predict Employee` → `Batch Prediction`

### Speaking Points
1. *(Show Confusion Matrix on **Model Comparison**)*: *"Our final model caught **22 of 47** actual attrition cases in the test set (`46.81%` recall, `59.46%` precision, `52.38%` F1-score). Missing 25 cases shows an honest limitation of a small dataset."*
2. *(Open **Predict Employee**)*: *"For a live demo, I click **Load High-Risk Example** and **Predict Attrition**. The model outputs **Likely to Leave** with **92.45%** estimated attrition probability (High risk). Below under **Why Did the Model Make This Prediction?**, red SHAP bars show features pushing the score higher, and green bars show features pushing it lower."*
3. *(Click **Load Low-Risk Example** → **Predict Attrition**)*: *"Loading the low-risk example outputs **Likely to Stay** (`0.09%`, Low risk)."*
4. *(Open **Batch Prediction**)*: *"Finally, I download the **Sample CSV (6 Employees)**, upload it, click **Run Prediction** (2 predicted to leave, 4 predicted to stay), and download the results CSV."*
