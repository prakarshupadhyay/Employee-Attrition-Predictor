# Academic ML Methodology Guide — AttritionAI (Project ID: 104)

A concise viva-ready guide explaining the machine learning concepts, pipeline design choices, and evaluation methodology used in **AttritionAI**.

---

## 1. Why Employee Attrition Prediction Is Supervised Classification
The target variable `Attrition` has two discrete categories: `Yes` (mapped to `1`, employee left) and `No` (mapped to `0`, employee stayed). Because we have historical labeled examples and want to predict a discrete category (plus a class membership probability), the problem is **supervised binary classification**, not regression.

## 2. Why the Dataset Is Imbalanced (and Why Accuracy Alone Is Insufficient)
In the IBM HR dataset (`n = 1,470`), **237 employees (`16.12%`)** left (`Yes`) and **1,233 (`83.88%`)** stayed (`No`) — an imbalance ratio of **5.2 : 1**.
- A trivial `DummyClassifier` that always predicts `No` achieves **`83.88%` accuracy** while identifying **zero** at-risk employees (`Recall = 0.00`).
- Therefore, accuracy is misleading under class imbalance. We prioritize **Average Precision (AP)**, **ROC-AUC**, **Recall**, **Precision**, and **F1-score** on the positive (`Yes`) class.

## 3. How Train-Test Splitting and Stratification Work
We partition the 1,470 records into **80% training (`1,176` rows)** and **20% held-out testing (`294` rows)** using `random_state=42`.
- **Stratification** forces both splits to preserve the same ~16.12% positive attrition ratio (`190 Yes / 986 No` in training; `47 Yes / 247 No` in testing), preventing random sampling skew on a small imbalanced dataset.

## 4. What Data Leakage Is and How We Prevent It
**Data leakage** occurs when information from the held-out test set influences preprocessing, feature selection, tuning, calibration, or threshold choice, producing artificially optimistic evaluation scores.
- In AttritionAI, the test partition (`294` rows) is isolated before any exploratory statistics used for modeling, imputation, scaling, one-hot encoding, hyperparameter tuning, calibration, or threshold selection.
- All stateful transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) live inside scikit-learn `Pipeline` / `ColumnTransformer` objects fitted strictly on training folds.

## 5. Why One-Hot Encoding and Feature Scaling Are Needed
- **One-Hot Encoding (`OneHotEncoder(handle_unknown="ignore")`)**: Nominal categories (`Department`, `JobRole`, `BusinessTravel`, `EducationField`, `OverTime`) have no numerical ordering. Arbitrary integer label encoding (e.g., `Sales=1, R&D=2, HR=3`) would falsely imply ordinal distance. One-hot encoding creates binary indicator columns and safely ignores unseen categories at inference time.
- **Ordinal Preservation**: Attributes with genuine ordered scales (`JobSatisfaction` 1-4, `JobLevel` 1-5, `WorkLifeBalance` 1-4) retain their integer ordering.
- **Standard Scaling (`StandardScaler`)**: Linear and distance-based models (**Logistic Regression** and **K-Nearest Neighbors**) are sensitive to feature magnitude (e.g., `MonthlyIncome` in thousands vs. `JobSatisfaction` 1-4). Scaling numerical features to zero mean and unit variance keeps regularization and Euclidean/Manhattan distances balanced. Tree-based models (**Decision Tree**, **Random Forest**, **Gradient Boosting**) split on feature thresholds and are scale-invariant.

## 6. How Cross-Validation Works
Instead of evaluating hyperparameters on a single validation split, **5-fold Stratified Cross-Validation (`StratifiedKFold`, `shuffle=True, random_state=42`)** divides the `1,176` training records into 5 stratified folds. Each model configuration is trained 5 times on 4 folds (`~941` rows) and evaluated on the remaining fold (`~235` rows), yielding **mean ± standard deviation** performance estimates across identical folds for fair comparison.

## 7. How Each Implemented Algorithm Works
1. **DummyClassifier (`most_frequent`)**: Predicts the majority class (`No`) for every employee; serves strictly as a sanity-check baseline.
2. **Logistic Regression**: Models the log-odds of attrition as a weighted linear combination of scaled/encoded features, regularized via L2 penalty (`C`) to prevent overfitting. Interpretable via signed coefficients.
3. **Decision Tree**: Recursively splits data using feature thresholds that maximize class purity (Gini impurity). Easy to visualize, but a single unpruned tree overfits easily.
4. **Random Forest**: Trains an ensemble of diverse Decision Trees on bootstrap samples and random feature subsets, averaging predicted probabilities to reduce variance and overfitting.
5. **Gradient Boosting**: Builds shallow Decision Trees sequentially where each new tree fits the residual gradient errors of prior trees, controlled by `learning_rate`, `max_depth`, and `subsample`.
6. **K-Nearest Neighbors (KNN)**: Classifies an employee based on the majority/distance-weighted labels of the `k` closest employees in scaled feature space.

## 8. What Hyperparameter Tuning Does
Hyperparameters (such as `C`, `max_depth`, `n_estimators`, `learning_rate`, `n_neighbors`) control model complexity before training begins. Bounded `GridSearchCV` / `RandomizedSearchCV` tests candidate combinations using 5-fold training CV (`scoring="average_precision"`). Tuned CV scores reflect **model-selection performance**, not final unbiased generalization — which is why we evaluate once on the untouched held-out test set afterward.

## 9. Confusion Matrices & Evaluation Metrics
A confusion matrix breaks predictions into **TP** (correctly flagged leavers), **TN** (correctly identified stayers), **FP** (false alarms), and **FN** (missed leavers):
- **Precision** $= \frac{TP}{TP + FP}$ (when the model flags attrition risk, how often is it right?)
- **Recall (Sensitivity)** $= \frac{TP}{TP + FN}$ (what fraction of actual leavers did the model catch?)
- **Specificity** $= \frac{TN}{TN + FP}$ (what fraction of stayers were correctly cleared?)
- **F1-score** $= \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ (harmonic mean balancing Precision and Recall)
- **ROC-AUC**: Area under the TPR-vs-FPR curve across all thresholds (`0.5` = random guessing, `1.0` = perfect ranking). Can look optimistic on imbalanced data because FPR uses the large `TN + FP` denominator.
- **Average Precision (AP)** vs. **Trapezoidal PR-AUC**: Average Precision computes the precision-weighted sum across recall steps ($AP = \sum_n (R_n - R_{n-1}) P_n$), avoiding optimistic linear interpolation between PR points that trapezoidal PR-AUC performs. Both focus directly on minority-class Precision/Recall trade-offs.

## 10. Class Weighting, Probability Calibration & Decision Thresholds
- **Class Weighting (`class_weight="balanced"`)**: Penalizes errors on the minority `Yes` class proportionally to inverse class frequency during training.
- **Probability Calibration & Brier Score**: Raw classifier scores (especially from trees or class-weighted models) do not always equal true empirical frequencies. **Brier Score** measures mean squared probability error ($\frac{1}{N}\sum (p_i - y_i)^2$, lower is better). **Sigmoid (Platt) calibration** fits a logistic mapping on out-of-fold logits when beneficial.
- **Decision Threshold Optimization**: The default `0.50` cutoff is rarely optimal when `16%` of employees leave or when class weights shift probabilities. Sweeping thresholds on **training out-of-fold probabilities** lets us select a threshold maximizing positive-class F1 without touching the test set.
- **Probability vs. Threshold vs. Risk Bands**: Estimated probabilities rank relative likelihood (`0.0` to `1.0`), the binary decision threshold determines `Yes`/`No` classification, and UI risk bands (`Low < 0.30`, `Moderate 0.30-<0.60`, `High >= 0.60`) are purely illustrative presentation groupings.

## 11. Why Model Persistence Is Required
Saving the complete fitted `Pipeline` (preprocessing + classifier) via `joblib` alongside its feature schema and threshold guarantees that interactive and batch predictions in Phase 3 apply the exact same imputation, scaling, and one-hot columns learned during training — without retraining on every app refresh.
