# 📊 Telecom Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to cancel their subscription next month, explains the key factors driving churn, and deploys an interactive **Streamlit** web app for real-time predictions.

## 💡 Business Problem
In subscription-based businesses, acquiring a new customer costs significantly more than retaining an existing one. By identifying high-risk customers early, retention teams can proactively offer targeted incentives (such as discounts or long-term contract upgrades) before the customer leaves.

## 🛠️ Tech Stack
**Data Processing & Analysis:** Python, pandas, NumPy
**Machine Learning:** scikit-learn, XGBoost
**Visualization:** Matplotlib, Seaborn
**Web App & Deployment:** Streamlit, joblib

## 🔄 Project Workflow
1. **Data Cleaning:** Dropped random identifier columns (`customerID`), fixed incorrect data types (`TotalCharges` blank spaces converted to `0` for brand-new `tenure == 0` customers), and encoded the target (`Yes`/`No` → `1`/`0`).
2. **Feature Encoding:** Applied one-hot encoding (`pd.get_dummies(drop_first=True)`) to convert categorical text features into numeric inputs while avoiding multicollinearity.
3. **Train / Test Split & Scaling:** Used an 80/20 stratified split to preserve the ~73% / ~27% class imbalance, and applied `StandardScaler` fit *only* on the training data to prevent data leakage.
4. **Model Comparison:** Trained a **Logistic Regression** baseline alongside an **XGBoost Classifier**, evaluating with **Precision, Recall, F1-score, and ROC-AUC** rather than relying solely on raw Accuracy.
5. **Deployment:** Saved the trained XGBoost model and column schema with `joblib` and wrapped them in a clean, interactive Streamlit web interface.

## 📈 What Drives Customer Churn?
Below are the top 10 most influential features identified by the XGBoost model:

![Top 10 Churn Features](feature_importance.png)

## 📂 Repository Structure
```text
├── app.py                        # Streamlit web application
├── model_triaining.py            # Data cleaning, training & evaluation script
├── plot_importance.py            # Generates the XGBoost feature importance chart
├── churn_model.pkl               # Saved XGBoost model
├── model_columns.pkl             # Saved feature column order for inference
├── feature_importance.png        # Top 10 features chart
├── requirements.txt              # Project dependencies
└── WA_Fn-UseC_-Telco-Customer-Churn.csv
