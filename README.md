# Agricultural Crop Prediction: Soil Metric Analysis

## 📌 Project Overview
This project leverages machine learning to assist farmers in optimizing crop yields by analyzing soil conditions. Using a dataset of soil metrics, the goal is to build multi-class classification models that predict the most suitable crop for a specific field. A key focus of the analysis is feature importance—identifying which single soil nutrient (Nitrogen, Phosphorous, Potassium, or pH) is the most critical predictor for crop success.

## 🚀 Key Business Questions
* **Predictive Modeling:** Can we accurately predict the optimal crop type based solely on soil composition?
* **Feature Importance:** Which soil metric (N, P, K, or pH) holds the highest predictive power for determining crop suitability?
* **Resource Optimization:** How can farmers prioritize soil testing budgets by focusing on the most impactful metrics?

## 🛠️ Technical Stack
* **Language:** Python 3.x
* **Libraries:**
    * **Pandas:** Data ingestion and manipulation.
    * **Scikit-learn:** Model building (Logistic Regression), data splitting (`train_test_split`), and performance evaluation (`f1_score`).
* **Input Data:** `soil_measures.csv` containing N, P, K, pH ratios and crop labels.

## 📊 Methodology & Insights

### 1. Data Preparation
* Loaded the dataset containing measures for Nitrogen (`N`), Phosphorous (`P`), Potassium (`K`), and soil acidity (`pH`).
* Confirmed data integrity by checking for missing values (none found) and validating the diversity of the target variable (22 unique crops, including rice, maize, coffee, and fruits). 
### 2. Model Training Strategy
* **Split:** Data was divided into training (80%) and testing (20%) sets to ensure robust evaluation.
* **Iterative Modeling:** Instead of a single model using all features, a loop was created to train a separate **Logistic Regression** model for *each individual feature*. This approach isolates the predictive contribution of every soil metric.

### 3. Performance Evaluation
* The **F1-Score** (weighted average) was used as the primary metric to evaluate performance, as it balances precision and recall across the multiple crop classes.

## 💻 Code Highlight: Iterative Feature Evaluation
The project uses a loop to train and evaluate distinct models for each feature, identifying the strongest predictor.

```python
# Train a logistic regression model for each feature
for feature in ['N', 'P', 'K', 'ph']:
    log_reg = LogisticRegression(multi_class='multinomial')
    log_reg.fit(X_train[[feature]], y_train)
    y_pred = log_reg.predict(X_test[[feature]])

    # Calculate F1 score
    f1 = metrics.f1_score(y_test, y_pred, average='weighted')
    feature_performance[feature] = f1
