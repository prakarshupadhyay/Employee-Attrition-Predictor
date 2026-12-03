# Three-Presenter Live Demonstration Guide — AttritionAI (Project ID: 104)

**Target Duration:** ~6 minutes total (~2 minutes per presenter)  
**Launch Command (before presentation):**
```powershell
cd "E:\College Projects\Employee-Attrition-Predictor"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Presenter 1 — Introduction, Dataset & Exploratory Data Analysis (~2 mins)

**Pages Used:** `Overview` -> `Dataset & Analysis`

### Speaking Points
1. *"Hello everyone. Today we are presenting **AttritionAI (Project ID: 104)**, a machine learning decision-support system that analyzes historical HR records to estimate employee attrition risk."*
2. *"Employee attrition means employees leaving an organization, which increases hiring and training costs. We used the IBM HR dataset containing **1,470 employees** and **35 columns**."*
3. *(Show **Overview** page)*: *"On the Overview page, we see that **237 employees (`16.12%`)** left and **1,233 (`83.88%`)** stayed, which makes this an imbalanced dataset (5.2 to 1)."*
4. *(Open **Dataset & Analysis** -> **Dataset Overview** & **Dataset Explorer**)*: *"We verified zero missing values and zero duplicates. In the explorer, HR analysts can filter by Department, Job Role, Attrition, or Overtime and export filtered CSVs without altering the raw file."*
5. *(Open **Exploratory Data Analysis** tab)*: *"Notice two strong patterns in the training data: employees working **Overtime** had **28.53%** attrition compared to **11.12%** without overtime, and newer employees (`0–1` years) or lower income bands had higher attrition rates. Importantly, these charts show statistical association, not proof of causation."*

### Quick Viva Q&A Backup
- *Why separate training data in EDA?* To avoid leaking test-set patterns into modeling decisions.

---

## Presenter 2 — Machine Learning Methodology & Model Comparison (~2 mins)

**Pages Used:** `Model Comparison` -> `About Project`

### Speaking Points
1. *(Open **About Project** workflow diagram)*: *"Our pipeline follows a strict leakage-free workflow: we first split the data 80/20 stratified (**1,176 training / 294 held-out test**), excluded ID/constant columns and sensitive demographics (`Age`, `Gender`, `MaritalStatus`), and fit all scaling and one-hot encoding inside 5-fold cross-validation."*
2. *(Open **Model Comparison** page)*: *"We compared six classifiers. First, look at `DummyClassifier`: by always guessing `No`, it gets **84.01% accuracy** but **0% recall**—proving why accuracy alone is misleading on imbalanced data."*
3. *"Among the five genuine models, **Logistic Regression** achieved the highest 5-fold CV Average Precision (**0.6494**) and also led held-out test Average Precision (**0.5815**, ROC-AUC **0.8011**). A simpler regularized linear model generalized better than deeper trees on this 1,176-row dataset."*
4. *(Show Confusion Matrix & Global SHAP chart)*: *"By optimizing the classification threshold on training out-of-fold predictions to **0.37** instead of `0.50`, test Recall improved from `36.17%` to **46.81%** (catching 22 of 47 leavers). Our Global SHAP chart shows `TotalWorkingYears`, `OverTime`, and `YearsAtCompany` carry the strongest overall influence in the model."*

### Quick Viva Q&A Backup
- *Why not use SMOTE?* Testing class weighting and threshold tuning inside CV gave cleaner control without synthesizing artificial one-hot-encoded rows.

---

## Presenter 3 — Live Prediction, SHAP & Batch Scoring Demo (~2 mins)

**Pages Used:** `Predict Employee` -> `Batch Prediction`

### Speaking Points
1. *(Open **Predict Employee**)*: *"Here an analyst enters the 27 model input attributes grouped into four clear sections—Job, Salary, Experience, and Workplace Conditions. For live demos, we can load legitimate profiles from the training partition."*
2. *(Click **Load High-Risk Example** -> **Predict Attrition**)*: *"We see the model's estimated attrition probability, binary classification (`Yes` at threshold `0.37`), and illustrative risk category. Below the probability gauge, our **SHAP contribution chart** explains why: rose bars pushed the model's log-odds output higher (e.g., `OverTime = Yes`), while green bars pushed it lower."*
3. *(Click **Load Low-Risk Example** -> **Predict Attrition**)*: *"Now loading a low-risk employee profile predicts `No` (`Low` risk), showing how longer experience and no overtime lower the output."*
4. *(Open **Batch Prediction**)*: *"For multiple employees, we download the **Sample CSV** (6 training records), upload it, validate all columns and values automatically, click **Run Prediction**, inspect the distribution chart and table, and click **Download Prediction Results CSV**."*
5. *"To conclude, this is strictly an **educational demonstration**: the dataset is small and synthetic, correlation is not causation, and predictions must never automate real employment decisions."*
