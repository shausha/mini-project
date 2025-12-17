import torch
import json
import joblib
import gradio as gr
from transformers import BertTokenizer, BertForSequenceClassification
from langchain_community.llms import CTransformers  # Import Llama model wrapper
import matplotlib.pyplot as plt
import plotly.express as px
import pandas as pd
import streamlit as st
from datetime import datetime
import re
# Load MCN-BERT Model
mcn_model_path = 'D:/mini_proj/code/checker/MCN_bert_p.pth'
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=24)
model.load_state_dict(torch.load(mcn_model_path, map_location=torch.device('cpu')))
model.eval()

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Load label encoder
label_encoder = joblib.load('D:/mini_proj/code/checker/label_encoder.pkl')

# Load the Llama model for conversational response generation
def load_llm():
    llm = CTransformers(
        model="TheBloke/Llama-2-7B-Chat-GGML",
        model_type="llama",
        max_new_tokens=512,
        temperature=0.5
    )
    return llm

llm = load_llm()  # Load the Llama model

# Function to predict disease based on symptoms
def predict_disease(symptoms):
    inputs = tokenizer(symptoms, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1).squeeze().tolist()
    label_index = probabilities.index(max(probabilities))  # Get index of the highest probability
    predicted_disease = label_encoder.inverse_transform([label_index])[0]  # Get disease name

    return predicted_disease, probabilities

# Function to generate recommendations based on the disease
def generate_recommendations(disease):
    if not disease:
        return "No valid disease predicted. Please try again with more specific symptoms."

    prompt = f"Please provide a detailed treatment plan and advice for managing {disease}. Include preventive measures."
    
    response = ""
    stop_pattern = r'[.!?]\s*$'  # Pattern to check for sentence end (., !, ? followed by whitespace or end of string)
    max_tokens = 1024  # Maximum number of tokens to be generated
    sentence_count = 0
    max_sentence_count = 5  # Stop after generating at least 5 sentences

    # Stream output from the LLM
    for output in llm.stream(prompt, max_tokens=max_tokens):
        response += output  # Accumulate the generated text
        
        # Check if the response ends with a complete sentence
        if re.search(stop_pattern, response.strip()):
            sentence_count += 1

        # Stop once we've hit the desired number of complete sentences
        if sentence_count >= max_sentence_count:
            break

    # Ensure we end with a full sentence
    response = response.strip()
    
    recommendations = response
    return recommendations

# Historical data storage
history_data = []

# Gradio interface for symptom checker
def symptom_checker(symptoms):
    disease, probabilities = predict_disease(symptoms)
    recommendations = generate_recommendations(disease)
    
    # Save the prediction with a timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    history_data.append({'timestamp': timestamp, 'disease': disease, 'probabilities': probabilities})
    
    return f"Predicted Disease: {disease}\nRecommendations: {recommendations}"

# Streamlit Dashboard
def display_dashboard():
    st.title("Disease Prediction and Monitoring Dashboard")
    
    # Create sidebar inputs for new symptoms
    st.sidebar.header("Enter Symptoms")
    symptoms_input = st.sidebar.text_area("Describe your symptoms")
    
    if st.sidebar.button("Predict Disease"):
        disease, probabilities = predict_disease(symptoms_input)
        st.sidebar.write(f"Predicted Disease: {disease}")
        recommendations = generate_recommendations(disease)
        st.sidebar.write(f"Recommendations: {recommendations}")
        
        # Store the result in history
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        history_data.append({'timestamp': timestamp, 'disease': disease, 'probabilities': probabilities})

    # Display historical data
    if history_data:
        st.subheader("Historical Predictions")
        
        # Display a table of previous predictions
        history_df = pd.DataFrame(history_data)
        st.write(history_df[['timestamp', 'disease']])
        
        # Plot probability distribution of the latest prediction
        st.subheader("Probability Distribution of Latest Prediction")
        if len(history_data) > 0:
            latest_data = history_data[-1]
            disease_labels = label_encoder.inverse_transform(range(24))  # Get all disease labels
            prob_df = pd.DataFrame({
                'Disease': disease_labels,
                'Probability': latest_data['probabilities']
            })
            fig = px.bar(prob_df, x='Disease', y='Probability', title="Disease Probability Distribution")
            st.plotly_chart(fig)
        
        # Plot the timeline of diseases over time
        st.subheader("Timeline of Disease Predictions")
        timeline_df = pd.DataFrame(history_data)
        timeline_df['timestamp'] = pd.to_datetime(timeline_df['timestamp'])
        fig_timeline = px.line(timeline_df, x='timestamp', y='disease', title="Disease Predictions Over Time")
        st.plotly_chart(fig_timeline)

# Run Gradio and Streamlit simultaneously
def run_dashboard():
    # Run the Streamlit dashboard
    st.set_page_config(layout="wide")
    display_dashboard()

if __name__ == "__main__":
    run_dashboard()
