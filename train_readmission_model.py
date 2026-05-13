import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('readmission_data.csv')
print(f"Data shape: {df.shape}")
print(f"Readmission rate: {df['readmitted_30d'].mean()*100:.1f}%")

# Encode categorical variables
categorical_cols = ['gender', 'primary_diagnosis', 'discharge_disposition', 'insurance']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col+'_enc'] = le.fit_transform(df[col])
    label_encoders[col] = le

# Feature columns
feature_cols = ['age', 'num_diagnoses', 'num_medications', 'length_of_stay',
                'hemoglobin', 'creatinine', 'sodium', 'prev_admissions_12m',
                'gender_enc', 'primary_diagnosis_enc', 'discharge_disposition_enc', 'insurance_enc']

X = df[feature_cols]
y = df['readmitted_30d']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train XGBoost
model = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42, eval_metric='logloss')
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n=== Model Performance ===")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"AUC-ROC:   {roc_auc_score(y_test, y_proba):.3f}")

# Feature importance
importance = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
importance = importance.sort_values('importance', ascending=False)
print("\n=== Top 5 Features ===")
print(importance.head())

# Save model and encoders
joblib.dump(model, 'readmission_model.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(feature_cols, 'feature_cols.pkl')

print("\nModel saved as 'readmission_model.pkl'")