import pandas as pd
import numpy as np
import fitz  # PyMuPDF
import json
import joblib
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import os

def run_training():
    print("🚀 Starting Professional AI Training...")
    
    # 1. Load REAL Dataset (Pima Indians / Sklearn Diabetes Research Data)
    print("📊 Loading Real Research Data (Sklearn Diabetes)...")
    data = load_diabetes()
    X = data.data
    # Convert to binary risk (1 if above median, 0 otherwise) for classification
    y = (data.target > np.median(data.target)).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 2. Compare Models
    print("🤖 Comparing Logistic, Linear, and SVM Models...")
    
    # Logistic
    log = LogisticRegression()
    log.fit(X_train_scaled, y_train)
    log_acc = accuracy_score(y_test, log.predict(X_test_scaled))
    
    # Linear (Thresholded)
    lin = LinearRegression()
    lin.fit(X_train_scaled, y_train)
    lin_preds = np.where(lin.predict(X_test_scaled) > 0.5, 1, 0)
    lin_acc = accuracy_score(y_test, lin_preds)
    
    # SVM
    svm = SVC(probability=True)
    svm.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test_scaled))
    
    # Select Best
    models = {'Logistic': log, 'Linear': lin, 'SVM': svm}
    accuracies = {'Logistic': log_acc, 'Linear': lin_acc, 'SVM': svm_acc}
    best_name = max(accuracies, key=accuracies.get)
    
    print(f"✅ Accuracy Results: {accuracies}")
    print(f"🏆 Best Model: {best_name}")
    
    # Save Model & Scaler
    joblib.dump(models[best_name], 'best_ai_model.pkl')
    joblib.dump(scaler, 'vitals_scaler.pkl')
    
    # 3. PDF Knowledge Extraction
    print("📖 Extracting Clinical Knowledge from Davidson's Medicine PDF...")
    pdf_path = "/Users/mc/Desktop/HealthcareSystem/DavidsonMedicine24th.pdf"
    if os.path.exists(pdf_path):
        doc = fitz.open(pdf_path)
        topics = ["Diabetes", "Hypertension", "Cardiology", "Infection", "Respiratory"]
        knowledge = {t: [] for t in topics}
        
        # Scan pages for high-value snippets
        for i in range(min(500, len(doc))):
            text = doc.load_page(i).get_text()
            text_lower = text.lower()
            for topic in topics:
                if topic.lower() in text_lower:
                    # Find start index case-insensitively
                    start_idx = text_lower.find(topic.lower())
                    # Extract roughly 250 characters around the topic
                    snippet = text[start_idx:start_idx+250].strip().replace('\n', ' ')
                    knowledge[topic].append({"page": i+1, "content": f"{topic}: {snippet}..."})
        
        with open('medical_knowledge.json', 'w') as f:
            json.dump(knowledge, f)
        print("✓ Knowledge Index Created.")
    else:
        print("⚠️ PDF not found. Skipping extraction.")

if __name__ == "__main__":
    run_training()
