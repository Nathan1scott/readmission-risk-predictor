import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

def generate_patient_data(n=5000):
    patients = []
    
    for i in range(n):
        # Demographics
        age = np.random.randint(18, 95)
        gender = np.random.choice(['M', 'F'])
        
        # Clinical features
        num_diagnoses = np.random.poisson(3)
        num_medications = np.random.poisson(4)
        length_of_stay = np.random.exponential(5)  # days
        length_of_stay = min(30, int(length_of_stay) + 1)
        
        # Lab values (simulated)
        hemoglobin = np.random.normal(12, 2)
        hemoglobin = max(6, min(18, hemoglobin))
        
        creatinine = np.random.normal(1.0, 0.5)
        creatinine = max(0.4, min(4.0, creatinine))
        
        sodium = np.random.normal(140, 4)
        sodium = max(125, min(155, sodium))
        
        # Previous admissions in last 12 months
        prev_admissions = np.random.poisson(0.5)
        
        # Primary diagnosis category (simplified)
        dx_categories = ['Heart Failure', 'COPD', 'Pneumonia', 'Diabetes', 'Other']
        primary_dx = np.random.choice(dx_categories, p=[0.2, 0.15, 0.15, 0.2, 0.3])
        
        # Discharge disposition
        discharge_disposition = np.random.choice(['Home', 'Home Health', 'SNF', 'Rehab'], p=[0.7, 0.15, 0.1, 0.05])
        
        # Insurance type (Medicare, Medicaid, Private, None)
        insurance = np.random.choice(['Medicare', 'Medicaid', 'Private', 'None'], p=[0.4, 0.2, 0.3, 0.1])
        
        # Create readmission label (30-day)
        # Simulate based on known risk factors
        risk_score = 0
        if age > 70: risk_score += 0.2
        if num_diagnoses > 5: risk_score += 0.2
        if length_of_stay > 7: risk_score += 0.15
        if hemoglobin < 10: risk_score += 0.2
        if creatinine > 1.5: risk_score += 0.15
        if prev_admissions > 1: risk_score += 0.25
        if primary_dx in ['Heart Failure', 'COPD']: risk_score += 0.2
        if discharge_disposition in ['SNF', 'Rehab']: risk_score += 0.1
        if insurance == 'Medicaid': risk_score += 0.1
        
        # Add noise
        risk_score += np.random.normal(0, 0.05)
        probability = min(0.95, max(0.05, risk_score))
        readmitted = 1 if np.random.random() < probability else 0
        
        patients.append({
            'patient_id': f'P{i+1:04d}',
            'age': age,
            'gender': gender,
            'num_diagnoses': num_diagnoses,
            'num_medications': num_medications,
            'length_of_stay': length_of_stay,
            'hemoglobin': round(hemoglobin, 1),
            'creatinine': round(creatinine, 2),
            'sodium': round(sodium, 1),
            'prev_admissions_12m': prev_admissions,
            'primary_diagnosis': primary_dx,
            'discharge_disposition': discharge_disposition,
            'insurance': insurance,
            'readmitted_30d': readmitted
        })
    
    df = pd.DataFrame(patients)
    df.to_csv('readmission_data.csv', index=False)
    print(f"Generated {len(df)} patient records")
    print(f"Readmission rate: {df['readmitted_30d'].mean()*100:.1f}%")
    return df

if __name__ == "__main__":
    generate_patient_data(5000)