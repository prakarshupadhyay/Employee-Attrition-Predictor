# Simple Project Explanation — AttritionAI (Project ID: 104)

*Written in plain, everyday English for university project presentations and viva questions.*

---

## 1. What Problem Does This Project Solve?
Companies spend a lot of time and money hiring and training employees. When employees leave unexpectedly (**employee attrition**), teams lose experience and productivity. **AttritionAI** is an educational tool that looks at historical employee records and estimates whether an employee pattern looks similar to employees who previously stayed or left—along with a plain-English explanation of *why* the model produced that score.

## 2. What Does Employee Attrition Mean?
**Employee attrition** simply means employees leaving a company (either by resigning or leaving for other reasons). In our dataset, the `Attrition` column is **`Yes`** if the employee left and **`No`** if the employee stayed.

## 3. What Is Inside the Dataset & How Was It Validated?
We use the **IBM HR Analytics Employee Attrition & Performance** dataset (`1,470` employee rows and `35` columns). Before doing any machine learning, our validation checks confirmed:
- **Zero missing values** and **zero duplicate rows**.
- **237 employees left (`16.12%`)** and **1,233 stayed (`83.88%`)**.

## 4. What Does Data Preprocessing Mean?
Raw spreadsheets cannot go directly into machine learning formulas. **Preprocessing** prepares the data cleanly:
- **Why some columns were excluded:**
  - `EmployeeNumber` is just an ID tag (like a roll number) and helps a model memorize instead of learn.
  - `EmployeeCount` (always `1`), `StandardHours` (always `80`), and `Over18` (always `Y`) never change across any employee, so they carry zero useful information.
  - `Age`, `Gender`, and `MaritalStatus` are sensitive personal attributes, so we kept them out of prediction inputs and used them only to audit fairness and study general patterns.
- **Why categorical variables need encoding:** Words like `"Sales"` or `"Travel_Frequently"` must be converted into `0`/`1` indicator columns (**one-hot encoding**) because math models only read numbers.
- **Why numerical scaling helps some models:** Salary (`MonthlyIncome` in thousands) has much larger numbers than `JobSatisfaction` (`1` to `4`). **Standard scaling** puts numbers on a comparable scale so models like Logistic Regression and K-Nearest Neighbors do not let big numbers overpower small ones.

## 5. How Training, Testing & Class Imbalance Work
- **Train–Test Split:** Think of this like studying with practice questions (`80%` = `1,176` employees) and saving an unseen exam paper (`20%` = `294` employees) for the final test. We use **stratified splitting** so both sets keep the same ~16% attrition rate.
- **Class Imbalance:** Only ~16% of employees left, while ~84% stayed. If a lazy model simply guesses `"No"` for everyone, it is right **84% of the time**—yet it catches **zero** leaving employees! That is why accuracy alone is not enough.

## 6. The Algorithms We Compared
- **Dummy Classifier (Baseline):** Always guesses `"No"`. Included only as a sanity check to prove real models beat blind guessing.
- **Logistic Regression (Selected Model):** Combines employee factors like a weighted scorecard to estimate attrition probability. Simple, fast, transparent, and achieved the best overall ranking score (**Average Precision = 0.6494** in cross-validation and **0.5815** on the final test).
- **Decision Tree:** Learns a flowchart of yes/no rules. Easy to read, but a single tree overfits easily.
- **Random Forest:** Combines hundreds of Decision Trees voting together for stability.
- **Gradient Boosting:** Builds small trees one after another, where each new tree tries to fix the previous trees' mistakes.
- **K-Nearest Neighbors (KNN):** Looks at the `k` most similar employees in the dataset and takes a majority vote.

## 7. Understanding Evaluation Metrics (With Everyday Examples)
- **Confusion Matrix:** A 2×2 scorecard showing 4 counts: correctly caught leavers (**TP**), correctly cleared stayers (**TN**), false alarms (**FP**), and missed leavers (**FN**).
- **Accuracy:** Total percentage of correct guesses out of all employees.
- **Precision:** *"When the model raises an attrition warning, how often is it actually right?"*
- **Recall:** *"Out of all employees who actually left, how many did the model catch?"*
- **F1-Score:** A balanced single score combining Precision and Recall.

## 8. How Prediction, Thresholds & SHAP Work
- **Classification Threshold (`0.37`):** Instead of using `50%` as the cutoff for saying `"Yes"`, we learned from training data that `37%` (`0.37`) gives a much better balance of Precision and Recall on this imbalanced dataset (`46.81%` Recall and `52.38%` F1 vs. only `36.17%` Recall at `0.50`).
- **SHAP Explainability:** SHAP acts like a breakdown receipt for a single prediction—showing which features (such as working overtime or short tenure) pushed the model's score higher (`rose` bars) or lower (`green` bars).

## 9. Limitations to Remember
- The dataset is small (`1,470` rows) and comes from one fictional company snapshot.
- Finding a pattern (**correlation**) does **not** prove what *caused* someone to quit.
- Removing `Age`, `Gender`, and `MaritalStatus` does not guarantee complete fairness because related attributes (like years of experience or salary) remain.
- This project is strictly for **academic learning**, never for real hiring or firing decisions.
