import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os


# 1. Load dataset
df = pd.read_csv("data/data.csv")

# 2. Drop useless identifier column
df = df.drop("customerID", axis=1)

# 3. Fix TotalCharges (convert text to numbers, turn blank spaces into NaN)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# 4. Handle the missing values created in step 3
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 5. Convert target column (Churn) from Yes/No to 1/0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# 6. Separate features (X) and target (y)
X = df.drop("Churn", axis=1)
y = df["Churn"]

# 7. One-Hot Encode all categorical (text) columns
X = pd.get_dummies(X, drop_first=True)

# 8. Convert any True/False columns to 1/0 integers
X = X.astype(int)

# 9. Split into Train (80%) and Test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 10. Scale features (fit ONLY on training data!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 11. Train Baseline Model: Logistic Regression
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

y_pred_lr = log_reg.predict(X_test_scaled)
y_prob_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

print("=== Logistic Regression (Baseline) ===")
print(classification_report(y_test, y_pred_lr))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob_lr), 4))

# 12. Train Challenger Model: XGBoost
xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    eval_metric="logloss"
)
xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

print("\n=== XGBoost (Challenger) ===")
print(classification_report(y_test, y_pred_xgb))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob_xgb), 4))

# 13. Save the model, scaler, and column names for the Streamlit app
joblib.dump(xgb, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("\nSaved churn_model.pkl, scaler.pkl, and model_columns.pkl!")