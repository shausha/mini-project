import json
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import gradio as gr
import joblib
from langchain_community.llms import CTransformers  # Import Llama model wrapper
import os
import re
import plotly.express as px
import pandas as pd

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

# Prediction history file (for storing user data)
history_file = "prediction_history.json"

# Function to ensure history file has valid content (creates if empty or invalid)
def ensure_valid_history_file():
    try:
        with open(history_file, 'r') as f:
            json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        with open(history_file, 'w') as f:
            json.dump({}, f)

# Ensure history file exists and is valid when the script starts
ensure_valid_history_file()

# Function to save user history
def save_user_history(user_id, symptoms, disease):
    ensure_valid_history_file()  # Ensure the file is valid
    with open(history_file, 'r+') as f:
        try:
            history = json.load(f)
        except json.JSONDecodeError:
            history = {}  # If reading fails, reset the history to empty
        
        if user_id not in history:
            history[user_id] = []
        
        # Add the current prediction and symptoms to the user's history
        history[user_id].append({"symptoms": symptoms, "disease": disease, "timestamp": pd.Timestamp.now().isoformat()})
        
        # Write the updated history back to the file
        f.seek(0)
        json.dump(history, f, indent=4)
        f.truncate()  # Ensure any leftover content from the previous write is cleared

# Function to retrieve user history
def get_user_history(user_id):
    ensure_valid_history_file()  # Ensure the file is valid
    with open(history_file, 'r') as f:
        try:
            history = json.load(f)
        except json.JSONDecodeError:
            history = {}  # If reading fails, reset the history to empty
        
        return history.get(user_id, [])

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
    for output in llm.stream(prompt, max_tokens=1024):  # Use a streaming generator
        response += output  # Accumulate the text as it is generated
        
        # Stop after a complete sentence (ends with a period, question mark, or exclamation mark)
        if re.search(r'[.!?]\s*$', response.strip()):  # Check for sentence end
            break

    recommendations = response.strip()  # Strip any trailing whitespace
    return recommendations

# Function to detect worsening condition
def detect_worsening_symptoms(user_id, current_symptoms):
    history = get_user_history(user_id)
    
    if not history:
        return None  # No history available
    
    # Compare current symptoms with the last saved symptoms
    last_entry = history[-1]
    last_symptoms = last_entry['symptoms']
    
    # Simple worsening detection: If more severe or additional symptoms are reported
    if len(current_symptoms) > len(last_symptoms):
        return "Alert: Your symptoms seem to be worsening. Please consult a healthcare provider."

    return None

# Function to plot disease history
def plot_disease_history(user_id):
    history = get_user_history(user_id)
    
    if not history:
        return None  # Return None if no history available for plotting
    
    # Prepare data for plotting
    df = pd.DataFrame(history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])  # Convert timestamp to datetime
    df['disease'] = df['disease'].apply(lambda x: x.replace("_", " ").title())  # Format disease names
    
    # Count occurrences of each disease over time
    disease_counts = df.groupby(['timestamp', 'disease']).size().reset_index(name='count')
    
    # Create interactive plot with date and time
    fig = px.line(disease_counts, x='timestamp', y='count', color='disease', 
                  title='Disease Predictions Over Time',
                  labels={'count': 'Number of Predictions', 'timestamp': 'Date and Time'},
                  markers=True)

    # Update layout to improve interactivity
    fig.update_layout(
        xaxis_title='Date and Time',
        yaxis_title='Number of Predictions',
        legend_title='Disease',
        hovermode='x unified',  # Unified hover info for better visibility
        xaxis=dict(
            rangeslider=dict(visible=True),
            type='date'
        ),
        showlegend=True
    )

    return fig

# Gradio interface for symptom checker
def symptom_checker(input_text):
    user_id, symptoms = input_text.split(',', 1)  # Split input into user_id and symptoms
    user_id = user_id.strip()
    symptoms = symptoms.strip()
    
    # Predict disease
    disease, probabilities = predict_disease(symptoms)
    
    # Save user's current prediction and symptoms
    save_user_history(user_id, symptoms, disease)
    
    # Generate recommendations for the predicted disease
    recommendations = generate_recommendations(disease)
    
    # Check for disease progression
    worsening_alert = detect_worsening_symptoms(user_id, symptoms)
    
    # Fetch the prediction history
    history = get_user_history(user_id)

    # Prepare history text
    history_text = f"History of Predictions:\n"
    for entry in history:
        history_text += f"Symptoms: {entry['symptoms']}\nPredicted Disease: {entry['disease']}\n---\n"

    # Plot disease history
    plot_fig = plot_disease_history(user_id)
    
    # Response text
    response = f"Predicted Disease: {disease}\nRecommendations: {recommendations}\n\n"
    
    if worsening_alert:
        response += f"{worsening_alert}\n"
    
    return response, history_text, plot_fig

# Building Gradio interface
def build_interface():
    # Combined input for symptoms and user ID
    combined_input = gr.Textbox(lines=2, placeholder="Enter User ID, then describe your symptoms here (e.g., 'user123, headache, fever')...")
    
    # Separate boxes for outputs
    response_output = gr.Textbox(label="Response", interactive=False, lines=10)
    history_output = gr.Textbox(label="History", interactive=False, lines=10)
    plot_output = gr.Plot(label="Disease Prediction History Plot")  # Interactive plot

    interface = gr.Interface(
        fn=symptom_checker,
        inputs=combined_input,
        outputs=[response_output, history_output, plot_output],
        title="AI-Powered Symptom Checker",
        description="Input your User ID and symptoms to get disease predictions, recommendations, and view your history.",
        live=False
    )

    # Launch the interface
    interface.launch(share=True)

if __name__ == "__main__":
    build_interface()