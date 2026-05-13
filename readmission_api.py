from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from io import BytesIO
from fastapi.responses import StreamingResponse
import datetime

# ============================================
# EMAIL CONFIGURATION - FULLY CONFIGURED
# ============================================
SENDER_EMAIL = "naniakwa@yahoo.com"
SENDER_PASSWORD = "pqbeaddvtmmspypt"   # Yahoo app password
# ============================================

app = FastAPI(title="Nathan Hospital Readmission Risk Predictor")

# Enable CORS (allows dashboard to connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and files
model_path = 'readmission_model.pkl'
encoders_path = 'label_encoders.pkl'
features_path = 'feature_cols.pkl'

if os.path.exists(model_path):
    model = joblib.load(model_path)
    print("✅ Model loaded successfully")
else:
    model = None
    print("❌ Model not found. Run train_readmission_model.py first")

if os.path.exists(encoders_path):
    label_encoders = joblib.load(encoders_path)
else:
    label_encoders = {}

if os.path.exists(features_path):
    feature_cols = joblib.load(features_path)
else:
    feature_cols = []

class PatientInput(BaseModel):
    age: int
    gender: str
    num_diagnoses: int
    num_medications: int
    length_of_stay: float
    hemoglobin: float
    creatinine: float
    sodium: float
    prev_admissions_12m: int
    primary_diagnosis: str
    discharge_disposition: str
    insurance: str

@app.get("/")
def root():
    return {"message": "Nathan Hospital Readmission Risk Predictor API", "status": "active"}

@app.post("/predict")
def predict_risk(patient: PatientInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        input_dict = patient.dict()
        
        # Encode categorical variables
        for col in ['gender', 'primary_diagnosis', 'discharge_disposition', 'insurance']:
            if col in label_encoders:
                le = label_encoders[col]
                if input_dict[col] in le.classes_:
                    input_dict[col+'_enc'] = int(le.transform([input_dict[col]])[0])
                else:
                    input_dict[col+'_enc'] = 0
            else:
                input_dict[col+'_enc'] = 0
        
        features = [float(input_dict[col]) for col in feature_cols]
        X = np.array(features).reshape(1, -1)
        
        prob = model.predict_proba(X)[0][1]
        risk_score = int(round(prob * 100))
        prediction = bool(prob >= 0.5)
        
        # Generate explanation
        explanation = []
        if patient.age > 70:
            explanation.append("Age > 70")
        if patient.num_diagnoses > 5:
            explanation.append("Multiple diagnoses (>5)")
        if patient.length_of_stay > 7:
            explanation.append("Long hospital stay (>7 days)")
        if patient.hemoglobin < 10:
            explanation.append("Low hemoglobin (<10 g/dL)")
        if patient.creatinine > 1.5:
            explanation.append("Elevated creatinine (>1.5 mg/dL)")
        if patient.prev_admissions_12m > 1:
            explanation.append("Prior admissions in last year")
        if patient.primary_diagnosis in ['Heart Failure', 'COPD']:
            explanation.append(f"High-risk diagnosis: {patient.primary_diagnosis}")
        
        return {
            "readmission_risk_score": risk_score,
            "high_risk": prediction,
            "recommendation": "Close outpatient follow-up within 7 days" if prediction else "Standard discharge plan",
            "contributing_factors": explanation[:5]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/generate_report")
def generate_report(patient: PatientInput):
    """Generate PDF report with Nathan Hospital branding"""
    
    # Get prediction first
    prediction = predict_risk(patient)
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.7*inch, bottomMargin=0.7*inch)
    styles = getSampleStyleSheet()
    elements = []
    
    # Title with Nathan Hospital
    title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor('#1e3c72'), spaceAfter=20, alignment=1)
    elements.append(Paragraph("Nathan Hospital Readmission Risk Assessment Report", title_style))
    elements.append(Spacer(1, 0.2*inch))
    
    # Date
    elements.append(Paragraph(f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Risk Score
    risk_score = prediction['readmission_risk_score']
    risk_level = "HIGH" if risk_score >= 50 else "LOW"
    risk_color = colors.HexColor('#dc3545') if risk_score >= 50 else colors.HexColor('#28a745')
    
    risk_data = [["Risk Score:", f"{risk_score}%"], ["Risk Level:", risk_level], ["Recommendation:", prediction['recommendation']]]
    risk_table = Table(risk_data, colWidths=[2*inch, 4*inch])
    risk_table.setStyle(TableStyle([('FONTNAME', (0,0), (-1,-1), 'Helvetica-Bold'), ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f0f7ff')), ('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('PADDING', (0,0), (-1,-1), 8)]))
    elements.append(risk_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Patient Info
    header_style = ParagraphStyle('CustomHeader', parent=styles['Heading2'], fontSize=12, textColor=colors.HexColor('#2a5298'), spaceAfter=10)
    elements.append(Paragraph("Patient Clinical Information", header_style))
    
    patient_info = [
        ["Age:", str(patient.age) + " years"], ["Gender:", patient.gender],
        ["Primary Diagnosis:", patient.primary_diagnosis], ["Number of Diagnoses:", str(patient.num_diagnoses)],
        ["Number of Medications:", str(patient.num_medications)], ["Length of Stay:", str(patient.length_of_stay) + " days"],
        ["Discharge Disposition:", patient.discharge_disposition], ["Insurance:", patient.insurance],
        ["Prior Admissions (12m):", str(patient.prev_admissions_12m)],
    ]
    patient_table = Table(patient_info, colWidths=[2*inch, 4*inch])
    patient_table.setStyle(TableStyle([('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f0f7ff')), ('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('PADDING', (0,0), (-1,-1), 6)]))
    elements.append(patient_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Lab Results
    elements.append(Paragraph("Laboratory Results", header_style))
    lab_data = [["Test", "Result", "Reference Range"],
                ["Hemoglobin", f"{patient.hemoglobin} g/dL", "12-16 g/dL"],
                ["Creatinine", f"{patient.creatinine} mg/dL", "0.6-1.2 mg/dL"],
                ["Sodium", f"{patient.sodium} mEq/L", "135-145 mEq/L"]]
    lab_table = Table(lab_data, colWidths=[2*inch, 1.5*inch, 2.5*inch])
    lab_table.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2a5298')), ('TEXTCOLOR', (0,0), (-1,0), colors.white), ('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('PADDING', (0,0), (-1,-1), 6)]))
    elements.append(lab_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Contributing Factors
    elements.append(Paragraph("Contributing Factors", header_style))
    factors = prediction.get('contributing_factors', [])
    if factors:
        for factor in factors:
            elements.append(Paragraph(f"• {factor}", styles['Normal']))
    else:
        elements.append(Paragraph("No significant risk factors identified.", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))
    
    # Recommendations
    elements.append(Paragraph("Clinical Recommendations", header_style))
    if risk_score >= 50:
        recs = ["Schedule follow-up within 7 days", "Medication reconciliation", "Patient education on warning signs"]
    else:
        recs = ["Schedule routine follow-up within 30 days", "Standard discharge education"]
    for rec in recs:
        elements.append(Paragraph(f"• {rec}", styles['Normal']))
    
    # Footer with Nathan Hospital
    footer = f'<para align="center" fontSize="8" textColor="gray">Nathan Hospital - Readmission Risk Report | ID: RRP-{datetime.datetime.now().strftime("%Y%m%d%H%M%S")}</para>'
    elements.append(Spacer(1, 0.5*inch))
    elements.append(Paragraph(footer, styles['Normal']))
    
    doc.build(elements)
    buffer.seek(0)
    
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=Nathan_Hospital_Readmission_Report_{datetime.datetime.now().strftime('%Y%m%d')}.pdf"}
    )

@app.post("/send_report")
def send_report_via_email(patient: PatientInput, provider_email: str):
    """Generate PDF and send to provider email from naniakwa@yahoo.com"""
    
    try:
        # Get prediction
        prediction = predict_risk(patient)
        risk_score = prediction['readmission_risk_score']
        risk_level = "HIGH" if risk_score >= 50 else "LOW"
        
        # Generate PDF
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.7*inch, bottomMargin=0.7*inch)
        styles = getSampleStyleSheet()
        elements = []
        
        title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor('#1e3c72'), spaceAfter=20, alignment=1)
        elements.append(Paragraph("Nathan Hospital Readmission Risk Assessment Report", title_style))
        elements.append(Spacer(1, 0.2*inch))
        elements.append(Paragraph(f"Report Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
        elements.append(Spacer(1, 0.3*inch))
        
        # Risk Section
        risk_data = [["Risk Score:", f"{risk_score}%"], ["Risk Level:", risk_level], ["Recommendation:", prediction['recommendation']]]
        risk_table = Table(risk_data, colWidths=[2*inch, 4*inch])
        risk_table.setStyle(TableStyle([('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('PADDING', (0,0), (-1,-1), 8)]))
        elements.append(risk_table)
        elements.append(Spacer(1, 0.3*inch))
        
        # Patient Info
        elements.append(Paragraph("Patient Information", ParagraphStyle('Header', parent=styles['Heading2'], fontSize=12)))
        patient_info = [["Age:", str(patient.age)], ["Diagnosis:", patient.primary_diagnosis], ["Length of Stay:", str(patient.length_of_stay) + " days"]]
        patient_table = Table(patient_info, colWidths=[2*inch, 4*inch])
        patient_table.setStyle(TableStyle([('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('PADDING', (0,0), (-1,-1), 6)]))
        elements.append(patient_table)
        
        # Footer
        footer = f'<para align="center" fontSize="8" textColor="gray">Nathan Hospital - Readmission Risk Report</para>'
        elements.append(Spacer(1, 0.5*inch))
        elements.append(Paragraph(footer, styles['Normal']))
        
        doc.build(elements)
        buffer.seek(0)
        
        # Create email from naniakwa@yahoo.com
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = provider_email
        msg['Subject'] = f"Nathan Hospital Readmission Risk Report - Risk Score: {risk_score}%"
        
        body = f"""
        Dear Provider,
        
        Please find attached the Nathan Hospital Readmission Risk Assessment Report.
        
        Patient Summary:
        - Age: {patient.age}
        - Primary Diagnosis: {patient.primary_diagnosis}
        - Risk Score: {risk_score}% ({risk_level} Risk)
        - Recommendation: {prediction['recommendation']}
        
        This report was generated automatically by the Nathan Hospital AI System.
        
        Best regards,
        Nathan Hospital Healthcare AI System
        """
        msg.attach(MIMEText(body, 'plain'))
        
        # Attach PDF
        part = MIMEBase('application', 'octet-stream')
        part.set_payload(buffer.getvalue())
        encoders.encode_base64(part)
        part.add_header('Content-Disposition', f'attachment; filename=Nathan_Hospital_Readmission_Report_{datetime.datetime.now().strftime("%Y%m%d")}.pdf')
        msg.attach(part)
        
        # Send email using Yahoo SMTP
        try:
            server = smtplib.SMTP('smtp.mail.yahoo.com', 587)
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
            server.quit()
            email_status = "sent successfully"
            print(f"✅ Email sent to {provider_email} from {SENDER_EMAIL}")
        except Exception as e:
            email_status = f"failed: {str(e)}"
            print(f"❌ Email error: {str(e)}")
        
        return {
            "success": True,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "email_status": email_status,
            "message": f"Report sent to {provider_email}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8003)