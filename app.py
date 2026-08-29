import streamlit as st
import pandas as pd
import joblib
import json
import os
import google.generativeai as genai
import google.api_core.exceptions
import shap
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import FunctionTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================
st.set_page_config(page_title="Diabetic Risk AI", page_icon="🩺", layout="wide")

# !!! PASTE YOUR API KEY HERE !!!
genai.configure(api_key="AIzaSyAu7m5BaNr0a-QO4hFc8WADt5bLmJfcZLM")

# ==========================================
# 2. HELPER FUNCTIONS (WITH CACHE & SAFETY)
# ==========================================
@st.cache_data(show_spinner=False)  
def call_gemini_safe(prompt):
    models_to_try = ['models/gemini-flash-latest', 'models/gemini-pro-latest']
    for model_name in models_to_try:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response.text
        except google.api_core.exceptions.NotFound:
            continue 
        except google.api_core.exceptions.ResourceExhausted:
            return "QUOTA_EXCEEDED"
        except Exception as e:
            return f"API_ERROR: {e}"
    return "MODEL_NOT_FOUND"

def return_data(x):
    return x

HISTORY_FILE = "chat_history.json"

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            try:
                return json.load(f)
            except:
                return {}
    return {}

def save_history(history_dict):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history_dict, f)

@st.cache_resource
def load_assets():
    try:
        pipeline = joblib.load('diabetes_pipeline.pkl')
        X_sample = joblib.load('X_train_sample.pkl')
        return pipeline, X_sample
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        st.stop()

pipeline, X_sample = load_assets()

@st.cache_resource
def get_explainer(_pipeline, _X_sample):
    predict_fn = lambda x: _pipeline.predict_proba(x)[:, 1]
    explainer = shap.KernelExplainer(predict_fn, _X_sample)
    return explainer

explainer = get_explainer(pipeline, X_sample)

# ==========================================
# 3. SESSION MANAGEMENT
# ==========================================
all_chats = load_history()

if "current_chat_id" not in st.session_state:
    if all_chats:
        st.session_state.current_chat_id = list(all_chats.keys())[-1]
    else:
        new_id = f"New Consultation {datetime.now().strftime('%H:%M')}"
        st.session_state.current_chat_id = new_id
        all_chats[new_id] = [{"role": "assistant", "content": "Hello! I am Dr. AI. Ready for analysis."}]
        save_history(all_chats)

# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.title("🗂️ Patient Records")
    
    if st.button("➕ Start New Patient", type="primary", use_container_width=True):
        new_id = f"Consultation {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        st.session_state.current_chat_id = new_id
        all_chats[new_id] = [{"role": "assistant", "content": "New consultation started."}]
        save_history(all_chats)
        st.rerun()

    st.markdown("---")

    chat_list = list(all_chats.keys())[::-1]
    if chat_list:
        if st.session_state.current_chat_id not in chat_list:
             st.session_state.current_chat_id = chat_list[0]    
        selected_chat = st.selectbox("Select Record:", chat_list, index=chat_list.index(st.session_state.current_chat_id))
        if selected_chat != st.session_state.current_chat_id:
            st.session_state.current_chat_id = selected_chat
            st.rerun()

    if selected_chat:
        with st.expander("⚙️ Options", expanded=False):
            new_name = st.text_input("Rename:", value=selected_chat)
            if st.button("Update Name"):
                if new_name and new_name != selected_chat:
                    all_chats[new_name] = all_chats.pop(selected_chat)
                    st.session_state.current_chat_id = new_name
                    save_history(all_chats)
                    st.rerun()
            
            chat_text = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in all_chats[selected_chat]])
            st.download_button("📤 Export", chat_text, f"{selected_chat}.txt")
            
            if st.button("🗑️ Delete", type="primary"):
                del all_chats[selected_chat]
                st.session_state.current_chat_id = list(all_chats.keys())[-1] if all_chats else None
                save_history(all_chats)
                st.rerun()

    st.markdown("---")
    st.header("🩺 Patient Vitals")
    
    high_bp = st.selectbox("High Blood Pressure?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    high_chol = st.selectbox("High Cholesterol?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    bmi = st.number_input("BMI", 10.0, 60.0, 28.0)
    smoker = st.selectbox("Smoker?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    stroke = st.selectbox("History of Stroke?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    heart_disease = st.selectbox("Heart Disease?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    phys_activity = st.selectbox("Physically Active?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    hvy_alcohol = st.selectbox("Heavy Alcohol Consumption?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    gen_health = st.slider("General Health (1=Good, 5=Poor)", 1, 5, 3)
    phys_health = st.slider("Days Poor Phys Health", 0, 30, 0)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Male" if x==1 else "Female")
    age = st.slider("Age Category (1-13)", 1, 13, 8)
    
    # THE AGE TRANSLATOR FIX
    age_map = {1:"18-24", 2:"25-29", 3:"30-34", 4:"35-39", 5:"40-44", 6:"45-49", 7:"50-54", 8:"55-59", 9:"60-64", 10:"65-69", 11:"70-74", 12:"75-79", 13:"80+"}
    real_age_str = age_map.get(age, "Unknown")
    st.caption(f"Age Group: {real_age_str}")

    analyze_btn = st.button("Analyze Risk", type="primary", use_container_width=True)

# ==========================================
# 5. MAIN APP INTERFACE
# ==========================================
if st.session_state.current_chat_id:
    current_id = st.session_state.current_chat_id
    st.subheader(f"📄 {current_id}")

    for message in all_chats[current_id]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if analyze_btn:
        # Note: If your terminal throws the UserWarning again, ensure these 12 keys 
        # exactly match the column names in your notebook's X_train.
        input_data = pd.DataFrame({
            'HighBlood_pressure': [high_bp],
            'HighCholestoral': [high_chol],
            'BMI': [bmi],
            'Smoker': [smoker],
            'Stroke': [stroke],
            'HeartDisease': [heart_disease],
            'Physical Activity': [phys_activity],
            'Heavy_Alcohol_Consumption': [hvy_alcohol],
            'General Health': [gen_health],
            'Physical Health': [phys_health],
            'Sex': [sex],
            'Age': [age]
        })

        try:
            # 1. PREDICT
            probability = pipeline.predict_proba(input_data)[0][1] * 100
            
            # 2. GENERATE SHAP PLOT
            with st.status("Generating Explanations...", expanded=True) as status:
                st.write("Calculating SHAP values...")
                shap_values = explainer.shap_values(input_data)
                status.update(label="Analysis Complete", state="complete", expanded=False)

            # 3. DISPLAY RESULTS
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.info(f"### Risk Probability: {probability:.1f}%")
                st.progress(int(probability))
            
            with col2:
                st.subheader("🔍 Why this score?")
                fig, ax = plt.subplots(figsize=(5, 4))
                shap.plots.waterfall(shap.Explanation(values=shap_values[0], 
                                                     base_values=explainer.expected_value, 
                                                     data=input_data.iloc[0], 
                                                     feature_names=input_data.columns), 
                                     show=False)
                st.pyplot(fig)

            # 4. AI DOCTOR EXPLANATION
            prompt = f"""
            Act as a specialist doctor.
            Patient Data: BMI {bmi}, Age {real_age_str}, HighBP {'Yes' if high_bp else 'No'}.
            RISK: {probability:.1f}%.
            1. Risk Level?
            2. Explain the result.
            3. Recommendations.
            """
            
            with st.spinner("Dr. AI is typing..."):
                ai_reply = call_gemini_safe(prompt)
                
                if ai_reply == "QUOTA_EXCEEDED":
                    ai_reply = f"Risk: {probability:.1f}%. (AI Quota Busy. Please wait 30 seconds and try again.)"
                elif "API_ERROR" in ai_reply or ai_reply == "MODEL_NOT_FOUND":
                    ai_reply = f"Risk: {probability:.1f}%. (AI Service Unavailable. Check API Key or Internet.)"

            with st.chat_message("assistant"):
                st.write(ai_reply)
            
            all_chats[current_id].append({"role": "assistant", "content": ai_reply})
            save_history(all_chats)

        except Exception as e:
            st.error(f"Prediction Error: {e}")

    # 6. FOLLOW UP CHAT
    if user_query := st.chat_input("Ask a follow-up..."):
        with st.chat_message("user"):
            st.write(user_query)
        all_chats[current_id].append({"role": "user", "content": user_query})
        
        with st.spinner("Thinking..."):
            context = all_chats[current_id][-2:] 
            full_prompt = f"Context: {context}\nUser: {user_query}"
            
            ai_reply = call_gemini_safe(full_prompt)
            
            if ai_reply == "QUOTA_EXCEEDED":
                ai_reply = "The AI is currently busy. Please wait a minute before the next message."
            elif "API_ERROR" in ai_reply or ai_reply == "MODEL_NOT_FOUND":
                ai_reply = "Connection Error. Please check your network."
                
        with st.chat_message("assistant"):
            st.write(ai_reply)
        all_chats[current_id].append({"role": "assistant", "content": ai_reply})
        save_history(all_chats)

else:
    st.info("Start a new consultation from the sidebar.")