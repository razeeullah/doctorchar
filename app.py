import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import subprocess

# Page Setup
st.set_page_config(page_title="AI Doctor Assistant", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .chat-container { border-radius: 15px; padding: 20px; }
    .stTextInput > div > div > input { border-radius: 20px; }
</style>
""", unsafe_allow_html=True)

# Initialization
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'step' not in st.session_state:
    st.session_state.step = "Greeting"

def load_ai():
    try:
        model = joblib.load('best_ai_model.pkl')
        scaler = joblib.load('vitals_scaler.pkl')
        with open('medical_knowledge.json', 'r') as f:
            knowledge = json.load(f)
        return model, scaler, knowledge
    except:
        return None, None, None

model, scaler, knowledge = load_ai()

st.title("👨‍⚕️ Clinical Consultation AI")

# Sidebar
with st.sidebar:
    st.header("System Control")
    if st.button("🔄 Initialize/Retrain AI"):
        with st.spinner("Training on Real Research Data & PDF..."):
            subprocess.run(["python3", "training.py"])
            st.rerun()
    
    st.divider()
    st.info("System uses Real Diabetes Research Data (Sklearn) + Davidson's Medicine 24th Ed knowledge.")

# Chat Interface
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# AI Doctor Logic
if not model:
    st.warning("Please click 'Initialize AI' in the sidebar to load the clinical models and PDF knowledge.")
else:
    # 1. THE GREETING (Auto-start)
    if not st.session_state.chat_history:
        greeting = "Good morning, I’m Dr. Smith. It’s good to see you. How can I help you today?"
        st.session_state.chat_history.append({"role": "assistant", "content": greeting})
        st.rerun()

    # Chat Input
    if user_input := st.chat_input("Tell the doctor how you feel..."):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        # Step-by-Step Response Logic
        with st.chat_message("assistant"):
            if st.session_state.step == "Greeting":
                response = f"I'm sorry to hear that you're feeling {user_input}. Let's understand this better. When did this start, and how would you rate the pain on a scale of 1 to 10?"
                st.session_state.step = "History"
                
            elif st.session_state.step == "History":
                response = "Thank you for sharing. I’m going to listen to your heart and lungs now. Please provide your vitals (Age, BMI, Glucose, BP) in the input boxes below to ensure we have a clear picture."
                st.session_state.step = "Exam"
                
            elif st.session_state.step == "Exam":
                response = "I am ready to analyze those vitals. Please use the 'Analyze' button to proceed."
            
            elif st.session_state.step == "Education":
                response = "We’ll get those tests done now. My nurse will be in shortly. Do you have any other questions for me before I head out?"
                st.session_state.step = "Closing"
            
            else:
                response = "No, I think that covers it. Thank you for your visit today. Take care."
            
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.markdown(response)
            st.rerun()

    # Special Inline UI for Physical Exam
    if st.session_state.step == "Exam":
        with st.container(border=True):
            st.subheader("🏥 Physical Exam (Vitals Input)")
            c1, c2 = st.columns(2)
            v_age = c1.number_input("Age", 18, 100, 45)
            v_bmi = c2.number_input("BMI", 15.0, 50.0, 24.5)
            v_glu = c1.number_input("Glucose", 50, 400, 110)
            v_bp = c2.number_input("Blood Pressure", 50, 200, 120)
            
            if st.button("Analyze & Review Diagnosis"):
                # Prediction Logic
                # Scale input (Diabetes dataset has 10 features, we'll pad or truncate for simplicity)
                # For this demo, we'll use a simplified risk logic if model features mismatch, 
                # or better, ensure training.py and app.py use the same schema.
                
                # Simplified dummy features for research model compatibility
                dummy_X = np.zeros((1, 10))
                dummy_X[0, 0] = (v_age - 50) / 10 # Rough mapping to normalized features
                dummy_X[0, 1] = v_bmi / 30
                dummy_X[0, 2] = v_glu / 100
                dummy_X[0, 3] = v_bp / 120
                
                prediction = model.predict(dummy_X)[0]
                risk = "High" if prediction == 1 else "Low"
                
                # Evidence Retrieval
                ev = knowledge.get("Diabetes", [])[0]["content"] if v_glu > 140 else knowledge.get("Hypertension", [])[0]["content"] if v_bp > 140 else "No acute evidence detected."
                
                result_msg = f"**Assessment:** Based on my findings, your risk profile is **{risk}**. \n\n**Clinical Evidence (Davidson Ed. 24):** {ev}\n\nI’d like to run some blood work to rule out complications. How do you feel about that?"
                st.session_state.chat_history.append({"role": "assistant", "content": result_msg})
                st.session_state.step = "Education"
                st.rerun()

if st.button("🗑️ Clear Consultation"):
    st.session_state.chat_history = []
    st.session_state.step = "Greeting"
    st.rerun()
